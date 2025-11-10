#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <string>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

using namespace std;

class Timer {
private:
    chrono::high_resolution_clock::time_point start;
    string label;
public:
    Timer(string label) {
        this->label = label;
        start = chrono::high_resolution_clock::now();
    }
    ~Timer() {
        auto end = chrono::high_resolution_clock::now();
        cout << label << " execution time: "
             << chrono::duration_cast<chrono::milliseconds>(end - start).count()
             << " ms \n";
    }
};

enum BlurAlgorithm {
    BOX_BLUR,
    GAUSSIAN_BLUR
};

string blurAlgorithmName(BlurAlgorithm algo) {
    if (algo == BOX_BLUR) {
        return "BOX_BLUR";
    } else if (algo == GAUSSIAN_BLUR) {
        return "GAUSSIAN_BLUR";
    } else {
        throw invalid_argument("Unknown BlurAlgorithm enum value");
    }
}

struct Params {
    string inputFile;
    string outputFile;
    int radius;
    BlurAlgorithm algo;

    string toString() const {
        return "inputFile=" + inputFile +
               ", outputFile=" + outputFile +
               ", radius=" + to_string(radius) +
               ", algo=" + blurAlgorithmName(algo);
    }
};

// =====================================================
// CUDA KERNELS
// =====================================================

// TODO use shared memory

__global__ void boxBlurRGB(const unsigned char* input,
                           unsigned char* output,
                           int width, int height, int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sumR = 0.0f;
    float sumG = 0.0f;
    float sumB = 0.0f;
    int count = 0;

    for (int ky = -radius; ky <= radius; ky++) {
        for (int kx = -radius; kx <= radius; kx++) {
            int px = min(max(x + kx, 0), width - 1);
            int py = min(max(y + ky, 0), height - 1);
            int idx = (py * width + px) * 3;

            sumB += input[idx + 0];
            sumG += input[idx + 1];
            sumR += input[idx + 2];
            count++;
        }
    }

    int outIdx = (y * width + x) * 3;
    output[outIdx + 0] = static_cast<unsigned char>(sumB / count);
    output[outIdx + 1] = static_cast<unsigned char>(sumG / count);
    output[outIdx + 2] = static_cast<unsigned char>(sumR / count);
}

__global__ void gaussianBlurRGB(const unsigned char* input,
                                unsigned char* output,
                                int width, int height,
                                int radius, const float* kernel)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
    float norm = 0.0f;

    for (int ky = -radius; ky <= radius; ky++) {
        for (int kx = -radius; kx <= radius; kx++) {
            int px = min(max(x + kx, 0), width - 1);
            int py = min(max(y + ky, 0), height - 1);
            int idx = (py * width + px) * 3;

            float w = kernel[(ky + radius) * (2 * radius + 1) + (kx + radius)];
            sumB += input[idx + 0] * w;
            sumG += input[idx + 1] * w;
            sumR += input[idx + 2] * w;
            norm += w;
        }
    }

    int outIdx = (y * width + x) * 3;
    output[outIdx + 0] = static_cast<unsigned char>(sumB / norm);
    output[outIdx + 1] = static_cast<unsigned char>(sumG / norm);
    output[outIdx + 2] = static_cast<unsigned char>(sumR / norm);
}

// =====================================================
// HELPERS
// =====================================================

vector<float> createGaussianKernel2D(int radius, float sigma)
{
    int size = 2 * radius + 1;
    vector<float> kernel(size * size);
    float sum = 0.0f;
    float invTwoSigma2 = 1.0f / (2.0f * sigma * sigma);

    for (int y = -radius; y <= radius; y++) {
        for (int x = -radius; x <= radius; x++) {
            float value = expf(-(x * x + y * y) * invTwoSigma2);
            kernel[(y + radius) * size + (x + radius)] = value;
            sum += value;
        }
    }
    for (float &v : kernel) {
        v /= sum;
    }
    return kernel;
}

cv::Mat readImageFromFile(const string& inputFile)
{
    Timer timer("readImageFromFile");
    cv::Mat inputImg = cv::imread(inputFile, cv::IMREAD_COLOR);
    if (inputImg.empty()) {
        throw invalid_argument("Image is empty or cannot be opened: " + inputFile);
    }

    if (inputImg.channels() != 3) {
        throw invalid_argument("Expected a 3-channel (color) image");
    }

    return inputImg;
}

void writeImageToFile(const cv::Mat& image, const string& outputFile)
{
    Timer timer("writeImageToFile");
    if (!cv::imwrite(outputFile, image)) {
        throw runtime_error("Failed to write image to: " + outputFile);
    }
}

template<typename T>
T* allocateDeviceMemory(size_t numElements)
{
    cout << "Allocating GPU device memory for " << numElements
         << " elements of size " << sizeof(T) << " bytes each\n";

    T* d_ptr = nullptr;
    cudaError_t err = cudaMalloc(&d_ptr, numElements * sizeof(T));
    if (err != cudaSuccess) {
        throw runtime_error("cudaMalloc failed: " + string(cudaGetErrorString(err)));
    }
    return d_ptr;
}

void deallocateDeviceMemory(void* d_ptr)
{
    if (d_ptr == nullptr) return;
    cout << "Deallocating GPU device memory\n";
    cudaError_t err = cudaFree(d_ptr);
    if (err != cudaSuccess) {
        throw runtime_error("cudaFree failed: " + string(cudaGetErrorString(err)));
    }
}

void copyToDevice(void* d_vector, const void* h_vector, size_t size)
{
    Timer timer("copyToDevice");
    cout << "Copying from host to device (" << size << ")\n";

    cudaError_t err = cudaMemcpy(d_vector, h_vector, size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        throw runtime_error("cudaMemcpy: " + string(cudaGetErrorString(err)));
    }
}

void copyFromDevice(void* h_vector, const void* d_vector, size_t size)
{
    Timer timer("copyFromDevice");
    cout << "Copying from device to host (" << size << ")\n";

    cudaError_t err = cudaMemcpy(h_vector, d_vector, size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy vector from device to host (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

void executeBlurKernel(const unsigned char *d_input, unsigned char *d_output, float* d_kernel,
                       int width, int height, int radius, BlurAlgorithm algo)
{
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    cout << "Executing blur kernel (grid: " << grid.x << "x" << grid.y
         << ", block: " << block.x << "x" << block.y << ") radius=" << radius << "\n";

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    if (algo == GAUSSIAN_BLUR) {
        gaussianBlurRGB<<<grid, block>>>(d_input, d_output, width, height, radius, d_kernel);
    } else if (algo == BOX_BLUR) {
        boxBlurRGB<<<grid, block>>>(d_input, d_output, width, height, radius);
    } else {
        throw invalid_argument("Unknown blur algorithm: " + blurAlgorithmName(algo));
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "GPU Kernel execution time: " << milliseconds << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
        throw runtime_error("Kernel launch failed: " + string(cudaGetErrorString(err)));
}

void processImage(const string& inputFile, const string& outputFile, const Params& params)
{
    Timer timer("processImage total");
    cout << "Reading image from " << inputFile << "\n";
    cv::Mat inputImg = readImageFromFile(inputFile);

    int height = inputImg.rows;
    int width  = inputImg.cols;
    int channels = inputImg.channels();

    size_t numElements = static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels);
    size_t size = numElements * sizeof(unsigned char);

    cout << "Image width=" << width << " height=" << height << " channels=" << channels << " totalSize=" << size << "\n";

    unsigned char* d_input = allocateDeviceMemory<unsigned char>(numElements);
    unsigned char* d_output = allocateDeviceMemory<unsigned char>(numElements);
    float* d_kernel = nullptr;

    copyToDevice(d_input, inputImg.data, size);

    if (params.algo == GAUSSIAN_BLUR) {
        float sigma = params.radius / 2.0f;
        vector<float> h_kernel = createGaussianKernel2D(params.radius, sigma);
        d_kernel = allocateDeviceMemory<float>(h_kernel.size());
        copyToDevice(d_kernel, h_kernel.data(), h_kernel.size() * sizeof(float));
    }

    executeBlurKernel(d_input, d_output, d_kernel, width, height, params.radius, params.algo);

    cv::Mat outputImg(height, width, CV_8UC3);
    copyFromDevice(outputImg.data, d_output, size);

    deallocateDeviceMemory(d_input);
    deallocateDeviceMemory(d_output);
    deallocateDeviceMemory(d_kernel);

    cout << "Writing image to " << outputFile << endl;
    writeImageToFile(outputImg, outputFile);
}

__host__ Params parseCommandLineArguments(int argc, char *argv[])
{
    Params params;
    params.inputFile = argv[1];
    params.outputFile = argv[2];
    params.radius = 10;
    params.algo = GAUSSIAN_BLUR;

    for (int i = 3; i < argc; i++) {
        string option(argv[i]);
        if (i + 1 >= argc) throw invalid_argument("Missing value for option " + option);
        i++;
        string value(argv[i]);
        if (option == "--radius") {
            try {
                params.radius = stoi(value);
            } catch (...) {
                throw invalid_argument("Invalid radius value: " + value);
            }
        } else if (option == "--algo") {
            if (value == blurAlgorithmName(BOX_BLUR))
                params.algo = BOX_BLUR;
            else if (value == blurAlgorithmName(GAUSSIAN_BLUR))
                params.algo = GAUSSIAN_BLUR;
            else
                throw invalid_argument("Unknown blur algorithm: " + value);
        } else {
            throw invalid_argument("Unknown argument: " + option);
        }
    }
    cout << "Params: " << params.toString() << "\n";
    return params;
}

// =====================================================
// MAIN
// =====================================================

int main(int argc, char** argv)
{
    if (argc < 3 || string(argv[1]) == "--help") {
        cerr << "Usage: " << argv[0] << " <input_image> <output_image> --radius <r> --algo <"
             << blurAlgorithmName(BOX_BLUR) << "|" << blurAlgorithmName(GAUSSIAN_BLUR) << ">\n";
        return 1;
    }

    try {
        Params params = parseCommandLineArguments(argc, argv);
        processImage(params.inputFile, params.outputFile, params);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    cudaDeviceReset();
    return 0;
}
