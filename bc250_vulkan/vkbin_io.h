#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

struct VkBinTensor {
    std::string name;
    uint32_t dtype_code = 0; // 0=f32, 1=f16, 2=i8, 3=i64, 4=u32
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

struct VkBinFile {
    uint64_t step = 0;
    float best_ppl = 999.0f;
    std::unordered_map<std::string, VkBinTensor> tensors;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "[VkBin] Cannot open %s\n", path.c_str()); return false; }
        char magic[8];
        f.read(magic, 8);
        if (memcmp(magic, "ECHO1VK1", 8) != 0) {
            fprintf(stderr, "[VkBin] Invalid magic in %s\n", path.c_str());
            return false;
        }
        uint32_t ver = 0, n_tensors = 0;
        f.read((char*)&ver, 4);
        f.read((char*)&step, 8);
        f.read((char*)&best_ppl, 4);
        f.read((char*)&n_tensors, 4);
        if (ver != 1) { fprintf(stderr, "[VkBin] Unsupported ver %u\n", ver); return false; }

        struct Entry { std::string name; uint32_t code; std::vector<uint64_t> shape; uint64_t off; uint64_t nbytes; };
        std::vector<Entry> entries(n_tensors);
        for (uint32_t i = 0; i < n_tensors; ++i) {
            uint32_t nlen = 0, ndim = 0;
            f.read((char*)&nlen, 4);
            entries[i].name.resize(nlen);
            f.read(entries[i].name.data(), nlen);
            f.read((char*)&entries[i].code, 4);
            f.read((char*)&ndim, 4);
            entries[i].shape.resize(ndim);
            if (ndim > 0) f.read((char*)entries[i].shape.data(), ndim * 8);
            f.read((char*)&entries[i].off, 8);
            f.read((char*)&entries[i].nbytes, 8);
        }
        tensors.clear();
        for (auto& e : entries) {
            VkBinTensor t;
            t.name = e.name;
            t.dtype_code = e.code;
            t.shape = std::move(e.shape);
            t.data.resize(e.nbytes);
            f.seekg((std::streamoff)e.off);
            f.read((char*)t.data.data(), (std::streamsize)e.nbytes);
            tensors[t.name] = std::move(t);
        }
        return true;
    }

    bool save(const std::string& path) const {
        std::vector<const VkBinTensor*> list;
        list.reserve(tensors.size());
        for (auto& kv : tensors) list.push_back(&kv.second);
        uint64_t header_sz = 8 + 4 + 8 + 4 + 4;
        for (auto* t : list) {
            header_sz += 4 + t->name.size() + 4 + 4 + 8 * t->shape.size() + 8 + 8;
        }
        uint64_t cur_off = (header_sz + 63ULL) & ~63ULL;
        std::vector<uint64_t> offsets;
        offsets.reserve(list.size());
        for (auto* t : list) {
            offsets.push_back(cur_off);
            cur_off = (cur_off + t->data.size() + 15ULL) & ~15ULL;
        }

        std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary);
        if (!f) { fprintf(stderr, "[VkBin] Cannot write %s\n", tmp.c_str()); return false; }
        f.write("ECHO1VK1", 8);
        uint32_t ver = 1, n_t = (uint32_t)list.size();
        f.write((const char*)&ver, 4);
        f.write((const char*)&step, 8);
        f.write((const char*)&best_ppl, 4);
        f.write((const char*)&n_t, 4);
        for (size_t i = 0; i < list.size(); ++i) {
            auto* t = list[i];
            uint32_t nlen = (uint32_t)t->name.size();
            uint32_t ndim = (uint32_t)t->shape.size();
            uint64_t nbytes = (uint64_t)t->data.size();
            f.write((const char*)&nlen, 4);
            f.write(t->name.data(), nlen);
            f.write((const char*)&t->dtype_code, 4);
            f.write((const char*)&ndim, 4);
            if (ndim > 0) f.write((const char*)t->shape.data(), ndim * 8);
            f.write((const char*)&offsets[i], 8);
            f.write((const char*)&nbytes, 8);
        }
        uint64_t pos = (uint64_t)f.tellp();
        static const char zeros[64] = {0};
        for (size_t i = 0; i < list.size(); ++i) {
            if (offsets[i] > pos) {
                f.write(zeros, (std::streamsize)(offsets[i] - pos));
                pos = offsets[i];
            }
            f.write((const char*)list[i]->data.data(), (std::streamsize)list[i]->data.size());
            pos += list[i]->data.size();
        }
        f.close();
        if (rename(tmp.c_str(), path.c_str()) != 0) {
            fprintf(stderr, "[VkBin] rename failed: %s -> %s\n", tmp.c_str(), path.c_str());
            return false;
        }
        return true;
    }
};
