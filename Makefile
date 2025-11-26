CXX = nvcc

CXXFLAGS += $(shell pkg-config --cflags --libs opencv4)
LDFLAGS += $(shell pkg-config --libs --static opencv)

all: clean build

build: 
	$(CXX) blur.cu --std c++17 `pkg-config opencv --cflags --libs` -o blur.exe -Wno-deprecated-gpu-targets $(CXXFLAGS) -I/usr/local/cuda/include -lcuda

run:
	./run.sh $(ARGS)

clean:
	rm -f blur.exe
