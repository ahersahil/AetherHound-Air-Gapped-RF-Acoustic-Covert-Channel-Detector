# AetherHound C++ DSP Matrix Engine Makefile
CXX ?= g++
CXXFLAGS = -O3 -Wall -fPIC -std=c++17 -march=native

TARGET_SO = src/dsp_fast.so
TARGET_DLL = src/dsp_fast.dll

all: $(TARGET_SO)

$(TARGET_SO): src/dsp_fast.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

clean:
	rm -f src/*.so src/*.dll src/*.o
