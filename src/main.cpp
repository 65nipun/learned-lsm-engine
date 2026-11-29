#include "lsm/db.hpp"
#include <iostream>
#include <sstream>
#include <string>

int main() {
    lsm::DB db("./my_lsm_data");

    std::cout << "=== Learned LSM-Tree DB (Step 7: WAL + MemTable + L0 SSTables) ===\n";
    std::cout << "MemTable keys: " << db.memtable_count()
              << " | L0 SSTable files: " << db.l0_file_count()
              << " | Seq: " << db.current_seq() << "\n";
    std::cout << "Commands: put <k> <v> | get <k> | del <k> | flush | stats | exit\n\n";

    std::string line;
    while (true) {
        std::cout << "lsm> ";
        if (!std::getline(std::cin, line)) break;

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) continue;

        if (cmd == "exit" || cmd == "quit") {
            break;
        } else if (cmd == "put") {
            std::string key, val;
            iss >> key;
            std::getline(iss >> std::ws, val);
            if (key.empty() || val.empty()) {
                std::cout << "Usage: put <key> <value>\n";
                continue;
            }
            db.put(key, val);
            std::cout << "OK (seq=" << db.current_seq() << ")\n";
        } else if (cmd == "get") {
            std::string key;
            iss >> key;
            auto res = db.get(key);
            std::cout << (res.has_value() ? ("\"" + *res + "\"\n") : "(nil)\n");
        } else if (cmd == "del") {
            std::string key;
            iss >> key;
            db.remove(key);
            std::cout << "OK (tombstone, seq=" << db.current_seq() << ")\n";
        } else if (cmd == "flush") {
            db.flush();
            std::cout << "Flushed MemTable to L0! Total L0 files: " << db.l0_file_count() << "\n";
        } else if (cmd == "stats") {
            std::cout << "MemTable Keys: " << db.memtable_count()
                      << " | MemTable Bytes: " << db.memtable_bytes()
                      << " | L0 Files: " << db.l0_file_count()
                      << " | Seq: " << db.current_seq() << "\n";
        } else {
            std::cout << "Unknown command: " << cmd << "\n";
        }
    }
    return 0;
}
