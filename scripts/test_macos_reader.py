"""CPU checks of historical build admission and ABI-qualified runtime discovery."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MacReaderTests(unittest.TestCase):

    def test_local_runtime_directory_is_excluded_from_distribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test = root / "loader.c"
            test.write_text(r'''
#include <stdio.h>
#include <string.h>
#define RTLD_NOW 1
#define RTLD_LOCAL 2
#define LIBAVFORMAT_VERSION_MAJOR 63
#define STR1(x) #x
#define STR(x) STR1(x)
#define VORK_LOCAL_AV_LIBDIR "/custom/lib"
static int seen;
static void *dlopen(const char *path, int flags) {
    if (strcmp(path, "/custom/lib/libavformat.63.dylib") == 0) seen = 1;
    if (strcmp(path, "@executable_path/vork-media/libavformat.63.dylib") == 0) seen = 2;
    if (!seen) return NULL;
    return &seen;
}
#include "avformat_library.h"
int main(void) { open_avformat(); return seen != EXPECTED; }
''')
            include = ROOT / "crates/vork-media/native"
            for flags in [["-DEXPECTED=1"], ["-DEXPECTED=2", "-DVORK_DIST_AVFORMAT_MAJOR=63"]]:
                exe = root / "loader"
                subprocess.run(["cc", "-Werror", "-D__APPLE__", "-I", include, *flags, test, "-o", exe], check=True)
                subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
