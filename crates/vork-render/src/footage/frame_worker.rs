use anyhow::{Context, Result};
use std::{sync::mpsc, thread, time::Duration};

/// Owns the decoder and one speculative picture. Requests use exact display
/// ordinals, so a seek can never consume a different picture's result.
pub(crate) struct FrameWorker<T> {
    requests: Option<mpsc::Sender<usize>>,
    frames: mpsc::Receiver<Result<T>>,
    thread: Option<thread::JoinHandle<()>>,
    loss: Option<crate::failure::SessionLoss>,
}

impl<T: Clone + Send + 'static> FrameWorker<T> {
    pub(crate) fn spawn(
        name: &str,
        initial: Option<usize>,
        loss: Option<crate::failure::SessionLoss>,
        idle: Option<Duration>,
        mut read: impl FnMut(usize) -> Result<T> + Send + 'static,
        exists: impl Fn(usize) -> bool + Send + 'static,
    ) -> Result<Self> {
        let (requests, input) = mpsc::channel();
        let (output, frames) = mpsc::channel();
        let thread = thread::Builder::new().name(name.into()).spawn(move || {
            let mut predicted = initial.map(|index| (index, read(index)));
            let mut last: Option<(usize, T)> = None;
            loop {
                let asked = idle.map_or_else(|| input.recv().ok(), |idle| input.recv_timeout(idle).ok());
                let Some(index) = asked else { break };
                if let Some((i, frame)) = &last
                    && *i == index
                {
                    if output.send(Ok(frame.clone())).is_err() {
                        break;
                    }
                    continue;
                }
                let frame = match predicted.take() {
                    Some((i, result)) if i == index => result,
                    _ => read(index),
                };
                let sequential = last
                    .as_ref()
                    .is_some_and(|(i, _)| i.checked_add(1) == Some(index));
                last = frame.as_ref().ok().map(|frame| (index, frame.clone()));
                if output.send(frame).is_err() {
                    break;
                }
                if last.is_some()
                    && sequential
                    && let Some(next) = index.checked_add(1)
                    && exists(next)
                {
                    predicted = Some((next, read(next)));
                }
            }
        })?;
        Ok(Self {
            requests: Some(requests),
            frames,
            thread: Some(thread),
            loss,
        })
    }

    pub(crate) fn frame(&mut self, index: usize) -> Result<T> {
        self.request(index).context("footage worker stopped")?
    }

    /// `None` once the worker has ended.
    fn request(&mut self, index: usize) -> Option<Result<T>> {
        self.requests.as_ref().unwrap().send(index).ok()?;
        self.frames.recv().ok()
    }
}

/// A worker that ends once nothing has been asked of it for a while, with its decoder and its pictures, and is
/// started again by the next request. Frames asked for one after another share one decoder; a scene kept between
/// looks holds none for long.
pub(crate) struct IdleWorker<T> {
    start: Box<dyn Fn() -> Result<FrameWorker<T>> + Send>,
    worker: Option<FrameWorker<T>>,
}

impl<T: Clone + Send + 'static> IdleWorker<T> {
    pub(crate) fn new(worker: Option<FrameWorker<T>>, start: impl Fn() -> Result<FrameWorker<T>> + Send + 'static) -> Self {
        Self { start: Box::new(start), worker }
    }

    pub(crate) fn frame(&mut self, index: usize) -> Result<T> {
        if let Some(mut worker) = self.worker.take() {
            if let Some(frame) = worker.request(index) {
                self.worker = Some(worker);
                return frame;
            }
            // It ended: idle, or by a panic, which starting over would hide.
            let ended = worker.thread.take().expect("a running worker").join();
            anyhow::ensure!(ended.is_ok(), "footage worker stopped");
        }
        self.worker.insert((self.start)()?).frame(index)
    }

    pub(crate) fn stop(&mut self) { self.worker = None; }
}

impl<T> Drop for FrameWorker<T> {
    fn drop(&mut self) {
        self.requests.take();
        if !self.loss.as_ref().is_some_and(crate::failure::SessionLoss::is_lost)
            && let Some(thread) = self.thread.take()
        {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_frames_keep_their_ordinals_across_holds_and_seeks() -> Result<()> {
        let (read_log, reads) = mpsc::channel();
        let mut worker = FrameWorker::spawn(
            "test footage",
            Some(0),
            None,
            None,
            move |index| {
                read_log.send(index)?;
                anyhow::ensure!(index != 3, "damaged picture");
                Ok(index)
            },
            |index| index < 5,
        )?;

        assert_eq!(worker.frame(0)?, 0);
        assert_eq!(worker.frame(1)?, 1);
        assert_eq!(worker.frame(1)?, 1);
        assert_eq!(worker.frame(2)?, 2);
        assert_eq!(worker.frame(0)?, 0);
        assert!(worker.frame(3).is_err());
        assert_eq!(worker.frame(4)?, 4);

        drop(worker);
        assert_eq!(reads.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3, 0, 3, 4]);
        Ok(())
    }

    #[test]
    fn an_idle_worker_ends_and_the_next_request_starts_another() -> Result<()> {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering::SeqCst}};
        // What a decoder holds: alive from the worker's start until its thread lets go of it.
        struct Held(Arc<AtomicUsize>);
        impl Drop for Held { fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); } }
        let (started, held) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let mut worker = IdleWorker::new(None, {
            let (started, held) = (started.clone(), held.clone());
            move || {
                started.fetch_add(1, SeqCst);
                held.fetch_add(1, SeqCst);
                let decoder = Held(held.clone());
                FrameWorker::spawn("test footage", None, None, Some(Duration::from_millis(500)),
                    move |index| { let _ = &decoder; anyhow::ensure!(index != 3, "damaged picture"); Ok(index) }, |index| index < 9)
            }
        });
        for index in [0, 1, 2, 2] { assert_eq!(worker.frame(index)?, index); }
        assert!(worker.frame(3).is_err());
        assert_eq!(worker.frame(4)?, 4);
        assert_eq!((started.load(SeqCst), held.load(SeqCst)), (1, 1), "consecutive frames share one decoder");
        let end = std::time::Instant::now() + Duration::from_secs(20);
        while held.load(SeqCst) > 0 { assert!(std::time::Instant::now() < end, "the idle decoder was kept"); thread::sleep(Duration::from_millis(20)); }
        assert_eq!(worker.frame(5)?, 5);
        assert_eq!((started.load(SeqCst), held.load(SeqCst)), (2, 1));
        worker.stop();
        assert_eq!(held.load(SeqCst), 0);
        assert_eq!(worker.frame(1)?, 1);
        assert_eq!(started.load(SeqCst), 3);

        let mut broken = IdleWorker::new(None, || FrameWorker::spawn("test footage", None, None, Some(Duration::from_secs(60)),
            |index| { assert_ne!(index, 1, "a broken decoder"); Ok(index) }, |_| false));
        assert_eq!(broken.frame(0)?, 0);
        assert!(broken.frame(1).is_err(), "a panic is reported");
        Ok(())
    }
}
