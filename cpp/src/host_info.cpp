#include "sparse/backend.hpp"

#include <fstream>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace sparse {

std::string host_cpu_name() {
#ifdef _WIN32
  HKEY key = nullptr;
  if (RegOpenKeyExA(HKEY_LOCAL_MACHINE,
                    "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0, KEY_READ,
                    &key) == ERROR_SUCCESS) {
    char buffer[256];
    DWORD size = sizeof(buffer);
    DWORD type = 0;
    const LONG status =
        RegQueryValueExA(key, "ProcessorNameString", nullptr, &type,
                         reinterpret_cast<LPBYTE>(buffer), &size);
    RegCloseKey(key);
    if (status == ERROR_SUCCESS && type == REG_SZ) {
      std::string name(buffer);
      while (!name.empty() && (name.back() == '\0' || name.back() == ' ')) {
        name.pop_back();
      }
      if (!name.empty()) {
        return name;
      }
    }
  }
  return "CPU";
#else
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    const std::string key = "model name";
    if (line.compare(0, key.size(), key) == 0) {
      const auto pos = line.find(':');
      if (pos != std::string::npos) {
        std::string name = line.substr(pos + 1);
        while (!name.empty() && name.front() == ' ') {
          name.erase(name.begin());
        }
        if (!name.empty()) {
          return name;
        }
      }
    }
  }
  return "CPU";
#endif
}

}  // namespace sparse
