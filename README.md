
# CUDA Image Blur

A GPU-accelerated image blurring application built with CUDA and OpenCV.
Supports both Box Blur and Gaussian Blur algorithms, leveraging NVIDIA GPUs for image processing.

This project is part of https://www.coursera.org/specializations/gpu-programming

# How it works
- Loads the input image using OpenCV.
- Allocates GPU memory and transfers the image data.
- Executes the selected blur kernel:
- Box Blur – Computes a simple average over neighboring pixels.
- Gaussian Blur – Computes a weighted average using Gaussian coefficients.
- Copies the blurred image back to the host (CPU).
- Saves the processed image using OpenCV.
- Reports timing information for all major processing stages.

# Build
``
make clean build
``

# Usage (single file)
``
./cuda_blur <input_image> <output_image> --radius <r> --algo <BOX_BLUR|GAUSSIAN_BLUR>
``

Parameters:
- <input_image> – Path to the input image file (e.g., .jpg, .png)
- <output_image> – Path to save the processed image
- --radius – Blur radius (integer, default: 10)
- --algo – Blur algorithm to use (BOX_BLUR or GAUSSIAN_BLUR)

# Usage (Process Multiple Example Files)
To process multiple example images from the data/ directory:
``
make run
``