/*
  speed_test - times networks one by one, to check the timing model of tools/timing against Espressif's real chips.
  tools/speed.py puts the networks into flash at MODELS_ADDR. Not needed on a board, but it runs there too.
*/
#include <Arduino.h>
#include <espdlx.h>
#include <esp_flash.h>
#include <spi_flash_mmap.h>

#define MODELS_ADDR 0x400000

struct Entry { char name[24]; uint32_t offset, size; };
struct Header { uint32_t magic, count; Entry e[12]; };

void setup() {
  Serial.begin(115200);
  static Header h;
  ESP_ERROR_CHECK(esp_flash_read(nullptr, &h, MODELS_ADDR, sizeof h));
  if (h.magic != 0x45455053) { Serial.println("SPEED no networks in flash"); return; }
  for (uint32_t i = 0; i < h.count; i++) {
    const void *p;
    spi_flash_mmap_handle_t map;
    ESP_ERROR_CHECK(spi_flash_mmap(MODELS_ADDR + h.e[i].offset, h.e[i].size, SPI_FLASH_MMAP_DATA, &p, &map));
    auto *m = new dl::Model((const char *)p);
    m->minimize();
    for (int cores = 1; cores <= 2; cores++) {
      const auto mode = cores == 1 ? dl::RUNTIME_MODE_SINGLE_CORE : dl::RUNTIME_MODE_MULTI_CORE;
      m->run(mode);
      const uint32_t t = micros();
      m->run(mode);
      Serial.printf("SPEED %s %d %u\n", h.e[i].name, cores, (unsigned)(micros() - t));
    }
    delete m;
    spi_flash_munmap(map);
  }
  Serial.println("SPEED DONE");
}
void loop() { delay(1000); }
