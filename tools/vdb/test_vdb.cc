// Generates malformed and valid OpenVDB fixtures for CTest regression checks.
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <openvdb/io/Stream.h>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + p.string());
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    if (!out) throw std::runtime_error("failed writing " + p.string());
}

static std::vector<uint8_t> read_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    const auto sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0) in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

template<typename T>
static void push_le(std::vector<uint8_t>& v, T x) {
    uint8_t b[sizeof(T)];
    std::memcpy(b, &x, sizeof(T));
    v.insert(v.end(), b, b + sizeof(T));
}

static void push_str(std::vector<uint8_t>& v, const std::string& s) {
    push_le<uint32_t>(v, uint32_t(s.size()));
    v.insert(v.end(), s.begin(), s.end());
}

static std::vector<uint8_t> make_header(uint8_t has_offsets) {
    std::vector<uint8_t> v;
    push_le<int64_t>(v, 0x56444220LL);
    push_le<uint32_t>(v, 225); // OPENVDB_FILE_VERSION
    push_le<uint32_t>(v, 13);
    push_le<uint32_t>(v, 1);
    push_le<uint8_t>(v, has_offsets);
    const char uuid[36] = {'0','0','0','0','0','0','0','0','-','0','0','0','0','-','0','0','0','0',
                           '-','0','0','0','0','-','0','0','0','0','0','0','0','0','0','0','0','0'};
    v.insert(v.end(), uuid, uuid + 36);
    return v;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: vork-vdb-testgen OUT_DIR");
        const std::filesystem::path out(argv[1]);
        std::filesystem::create_directories(out);

        // 1. Exact 60-byte reproducer from issue #5711.
        const uint8_t issue5711[60] = {
            0x20,0x42,0x44,0x56,0x00,0x00,0x00,0x00,0xe1,0x00,0x00,0x00,0x20,0x00,0x20,0x42,
            0x44,0x56,0x00,0x20,0x00,0x00,0x00,0x00,0x00,0x00,0xe1,0x42,0x44,0x56,0x00,0x20,
            0x42,0x00,0x00,0x00,0x00,0x00,0x0d,0x00,0xe1,0x00,0x00,0x42,0x44,0x56,0x44,0x00,
            0x00,0x00,0x3d,0x00,0x56,0x00,0x00,0x0d,0x00,0xe1,0x00,0x00,
        };
        write_bytes(out / "oom-issue-5711.vdb", std::vector<uint8_t>(issue5711, issue5711 + 60));

        // 2. Oversize file MetaMap count.
        {
            auto v = make_header(1);
            push_le<uint32_t>(v, 0x7fffffffU);
            write_bytes(out / "meta-count-oom.vdb", v);
        }

        // 3. Oversize metadata string length.
        {
            auto v = make_header(1);
            push_le<uint32_t>(v, 1);
            push_le<uint32_t>(v, 0x7fffffffU);
            write_bytes(out / "meta-string-oom.vdb", v);
        }

        // 4. Oversize metadata value length.
        {
            auto v = make_header(1);
            push_le<uint32_t>(v, 1);
            push_str(v, "k");
            push_str(v, "string");
            push_le<uint32_t>(v, 0x7fffffffU);
            write_bytes(out / "meta-value-oom.vdb", v);
        }

        // 5. Oversize grid count.
        {
            auto v = make_header(1);
            push_le<uint32_t>(v, 0); // 0 file metadata
            push_le<int32_t>(v, 0x7fffffff);
            write_bytes(out / "grid-count-oom.vdb", v);
        }

        // 6. Backward grid end offset (repeated descriptor seek loop).
        {
            auto v = make_header(1);
            push_le<uint32_t>(v, 0); // 0 file metadata
            push_le<int32_t>(v, 1000000);
            const int64_t desc_pos = int64_t(v.size());
            push_str(v, "density");
            push_str(v, "Tree_float_5_4_3");
            push_str(v, "");
            push_le<int64_t>(v, desc_pos);
            push_le<int64_t>(v, desc_pos);
            push_le<int64_t>(v, desc_pos);
            write_bytes(out / "grid-backward-offset.vdb", v);
        }

        // 7. DelayedLoadMetadata declaring absurd leaf count in tiny payload.
        {
            auto v = make_header(1);
            push_le<uint32_t>(v, 1);
            push_str(v, "file_delayed_load");
            push_str(v, "__delayedload");
            push_le<uint32_t>(v, 12);
            push_le<uint32_t>(v, 0x7fffffffU); // count
            push_le<uint32_t>(v, 0);           // uncompressed mask bytes
            push_le<uint32_t>(v, 0xffffffffU); // no compressed sizes
            push_le<int32_t>(v, 0);
            write_bytes(out / "delayed-load-oom.vdb", v);
        }

        // 8. Valid multi-grid + instanced .vdb, plus mutations inside the tree/buffers.
        openvdb::initialize();
        auto density = openvdb::FloatGrid::create(0.0f);
        density->setName("density");
        density->setTransform(openvdb::math::Transform::createLinearTransform(0.25));
        for (int z = 0; z < 8; ++z)
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x)
                    density->tree().setValue(openvdb::Coord(x, y, z), float(x + y + z + 1) * 0.05f);
        auto inst = density->copyGrid();
        inst->setName("density_inst");
        const auto valid_path = out / "valid.vdb";
        {
            openvdb::io::File f(valid_path.string());
            f.setCompression(openvdb::io::COMPRESS_BLOSC | openvdb::io::COMPRESS_ACTIVE_MASK);
            f.write(openvdb::GridPtrVec{density, inst});
            f.close();
        }

        // 8b. Multi-leaf grid whose DelayedLoadMetadata exercises BLOSC_PAD_BYTES padding.
        {
            auto sphere = openvdb::FloatGrid::create(0.0f);
            sphere->setName("density");
            sphere->setTransform(openvdb::math::Transform::createLinearTransform(0.125));
            auto acc = sphere->getAccessor();
            for (int z = -7; z <= 7; ++z)
                for (int y = -7; y <= 7; ++y)
                    for (int x = -7; x <= 7; ++x)
                        if (x*x + y*y + z*z < 49) acc.setValue(openvdb::Coord(x, y, z), 1.0f);
            openvdb::io::File f((out / "multileaf.vdb").string());
            f.write(openvdb::GridPtrVec{sphere});
            f.close();
        }

        // 9. Mutate valid.vdb's blosc chunk size at blockPos+65 to 4 GiB.
        auto valid = read_bytes(valid_path);
        // Locate grid 0's blockPos from its GridDescriptor.
        // Header (57) + file meta (4) + gridCount (4) + "density" (4+7) + "Tree_float_5_4_3" (4+16) + "" (4)
        // Parse offsets dynamically to stay independent of metadata contents.
        size_t p = 57;
        auto rd32 = [&](size_t& off) {
            uint32_t x = 0; std::memcpy(&x, valid.data() + off, 4); off += 4; return x;
        };
        auto rd64 = [&](size_t& off) {
            int64_t x = 0; std::memcpy(&x, valid.data() + off, 8); off += 8; return x;
        };
        uint32_t fmeta = rd32(p);
        for (uint32_t i = 0; i < fmeta; ++i) {
            p += rd32(p); p += rd32(p); p += rd32(p);
        }
        (void)rd32(p); // gridCount
        p += rd32(p);  // uniqueName
        p += rd32(p);  // gridType
        p += rd32(p);  // parent
        const int64_t grid_pos = rd64(p);
        const int64_t block_pos = rd64(p);
        (void)rd64(p); // end_pos

        // Blosc chunk size lies right after leaf valueMask (64B) + mask metadata byte (1B).
        {
            auto m = valid;
            const size_t chunk_len_off = size_t(block_pos) + 64 + 1;
            if (chunk_len_off + 8 <= m.size()) {
                int64_t huge = int64_t(4ULL << 30);
                std::memcpy(m.data() + chunk_len_off, &huge, 8);
            }
            write_bytes(out / "blosc-chunk-oom.vdb", m);
        }

        // RootNode numChildren lies inside topology after grid compression, grid meta, transform,
        // bufferCount (4B), background (4B), numTiles (4B).
        {
            auto m = valid;
            size_t q = size_t(grid_pos) + 4; // compression
            uint32_t gmeta = rd32(q);
            for (uint32_t i = 0; i < gmeta; ++i) {
                q += rd32(q); q += rd32(q); q += rd32(q);
            }
            q += rd32(q); // transform map type ("UniformScaleMap")
            // UniformScaleMap writes 5 Vec3d (5*24 = 120 bytes)
            q += 120;
            q += 4; // TreeBase bufferCount
            q += 4; // RootNode mBackground (float)
            q += 4; // RootNode numTiles
            if (q + 4 <= m.size()) {
                uint32_t huge = 0x7fffffffU;
                std::memcpy(m.data() + q, &huge, 4);
            }
            write_bytes(out / "root-children-oom.vdb", m);
        }

        // 10. Valid non-seekable (has_offsets == 0) multi-grid stream, plus a
        // malformed second grid that an envelope check of grid 0 alone would miss.
        {
            auto other = openvdb::FloatGrid::create(0.0f);
            other->setName("other");
            other->setTransform(openvdb::math::Transform::createLinearTransform(0.25));
            other->tree().setValue(openvdb::Coord(0, 0, 0), 1.0f);

            std::ostringstream oss(std::ios::binary);
            openvdb::io::Stream(oss).write(openvdb::GridPtrVec{density, other});
            const std::string s = oss.str();
            write_bytes(out / "stream-valid.vdb", std::vector<uint8_t>(s.begin(), s.end()));

            std::ostringstream one(std::ios::binary);
            openvdb::io::Stream(one).write(openvdb::GridPtrVec{density});
            const std::string one_str = one.str();
            std::vector<uint8_t> m(one_str.begin(), one_str.end());
            // Advance past header (57 bytes) and file metadata to gridCount.
            size_t off = 57;
            auto rd32m = [&](size_t& cur) {
                uint32_t x = 0; std::memcpy(&x, m.data() + cur, 4); cur += 4; return x;
            };
            const uint32_t meta_n = rd32m(off);
            for (uint32_t i = 0; i < meta_n; ++i) {
                off += rd32m(off); off += rd32m(off); off += rd32m(off);
            }
            const int32_t two = 2;
            std::memcpy(m.data() + off, &two, 4);
            // Append a second grid descriptor + compression + absurd metadata count.
            push_str(m, "other");
            push_str(m, "Tree_float_5_4_3");
            push_str(m, "");
            push_le<int64_t>(m, 0);
            push_le<int64_t>(m, 0);
            push_le<int64_t>(m, 0);
            push_le<uint32_t>(m, 0);          // grid compression
            push_le<uint32_t>(m, 0x7fffffffU); // absurd grid metadata count
            write_bytes(out / "stream-second-grid-oom.vdb", m);
        }

        // 11. Seekable multi-grid .vdb where an unrequested sibling grid has a
        // corrupt metadata count: reading "density" must skip the sibling body,
        // while reading "unused" must reject it cleanly without OOM.
        {
            auto unused = openvdb::FloatGrid::create(0.0f);
            unused->setName("unused");
            unused->setTransform(openvdb::math::Transform::createLinearTransform(0.25));
            unused->tree().setValue(openvdb::Coord(1, 2, 3), 0.5f);
            const auto sib_path = out / "unread-sibling.vdb";
            {
                openvdb::io::File f(sib_path.string());
                f.write(openvdb::GridPtrVec{density, unused});
                f.close();
            }
            auto m = read_bytes(sib_path);
            size_t off = 57;
            auto rd32m = [&](size_t& cur) {
                uint32_t x = 0; std::memcpy(&x, m.data() + cur, 4); cur += 4; return x;
            };
            auto rd64m = [&](size_t& cur) {
                int64_t x = 0; std::memcpy(&x, m.data() + cur, 8); cur += 8; return x;
            };
            const uint32_t meta_n = rd32m(off);
            for (uint32_t i = 0; i < meta_n; ++i) {
                off += rd32m(off); off += rd32m(off); off += rd32m(off);
            }
            (void)rd32m(off); // gridCount
            // Skip grid 0 descriptor -> seek to grid 0 end_pos.
            off += rd32m(off); off += rd32m(off); off += rd32m(off);
            (void)rd64m(off); (void)rd64m(off);
            off = size_t(rd64m(off));
            // Parse grid 1 descriptor to find grid 1's grid_pos.
            off += rd32m(off); off += rd32m(off); off += rd32m(off);
            const int64_t grid1_pos = rd64m(off);
            const size_t grid1_meta_off = size_t(grid1_pos) + 4; // after grid compression
            if (grid1_meta_off + 4 <= m.size()) {
                const uint32_t huge = 0x7fffffffU;
                std::memcpy(m.data() + grid1_meta_off, &huge, 4);
            }
            write_bytes(sib_path, m);
        }

        // 12. An upper node that ends after its masks: the child mask is set, but the slots still
        // hold the background, which a destructor would free as a child node.
        {
            auto half = openvdb::FloatGrid::create(1.5f);
            half->setName("density");
            half->setTransform(openvdb::math::Transform::createLinearTransform(0.25));
            half->tree().setValue(openvdb::Coord(0, 0, 0), 1.0f);
            const auto half_path = out / "half-read-node.vdb";
            {
                openvdb::io::File f(half_path.string());
                f.setCompression(openvdb::io::COMPRESS_BLOSC | openvdb::io::COMPRESS_ACTIVE_MASK);
                f.write(openvdb::GridPtrVec{half});
                f.close();
            }
            auto m = read_bytes(half_path);
            size_t q = 57;
            auto skip_meta = [&] {
                uint32_t n = 0; std::memcpy(&n, m.data() + q, 4); q += 4;
                for (uint32_t i = 0; i < 3 * n; ++i) {
                    uint32_t len = 0; std::memcpy(&len, m.data() + q, 4); q += 4 + len;
                }
            };
            auto skip_str = [&] { uint32_t len = 0; std::memcpy(&len, m.data() + q, 4); q += 4 + len; };
            skip_meta();
            q += 4; // gridCount
            skip_str(); skip_str(); skip_str(); // name, type, parent
            int64_t pos = 0; std::memcpy(&pos, m.data() + q, 8);
            q = size_t(pos) + 4; // compression
            skip_meta();
            skip_str(); // transform map type
            q += 120 + 4 + 4 + 4 + 4 + 12; // map, bufferCount, background, numTiles, numChildren, origin
            q += 2 * 4096; // child and value masks of the 32^3 node
            if (q + 9 > m.size()) throw std::runtime_error("half-read-node: unexpected layout");
            m[q] = 6; // all values follow
            std::memset(m.data() + q + 1, 0, 8); // in an empty chunk
            write_bytes(half_path, m);
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vork-vdb-testgen: " << e.what() << '\n';
        return 1;
    }
}
