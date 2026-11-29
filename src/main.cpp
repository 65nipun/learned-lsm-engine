#include "lsm/db.hpp"
#include <iostream>
#include <sstream>
#include <string>

int main() {
    lsm::DB db("./my_lsm_data");

    std::cout << "=== Learned LSM-Tree DB (Step 4: WAL + MemTable Engine) ===\n";
    std::cout << "Recovered keys: " << db.memtable_count()
              << " | Current seq: " << db.current_seq() << "\n";
    std::cout << "Commands:\n"
              << "  put <key> <value>\n"
              << "  get <key>\n"
              << "  del <key>\n"
              << "  stats\n"
              << "  exit\n\n";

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
            if (key.empty()) {
                std::cout << "Usage: get <key>\n";
                continue;
            }
            auto res = db.get(key);
            if (res.has_value()) {
                std::cout << "\"" << *res << "\"\n";
            } else {
                std::cout << "(nil)\n";
            }
        } else if (cmd == "del") {
            std::string key;
            iss >> key;
            if (key.empty()) {
                std::cout << "Usage: del <key>\n";
                continue;
            }
            db.remove(key);
            std::cout << "OK (tombstone written, seq=" << db.current_seq() << ")\n";
        } else if (cmd == "stats") {
            std::cout << "Keys in MemTable: " << db.memtable_count()
                      << " | RAM Bytes: " << db.memtable_bytes()
                      << " | Seq: " << db.current_seq() << "\n";
        } else {
            std::cout << "Unknown command: " << cmd << "\n";
        }
    }

    return 0;
}
