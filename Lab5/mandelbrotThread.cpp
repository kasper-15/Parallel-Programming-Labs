#include <iostream>
#include <thread>
#include <vector>
#include "mandelbrotSerial.h"

void workerThreadStart(int startRow, int numRows, float x0, float y0, float x1, float y1, int width, int height, int maxIterations, int output[]) {
    mandelbrotSerial(x0, y0, x1, y1, width, height, startRow, numRows, maxIterations, output);
}

void mandelbrotThread(int width, int height, float x0, float y0, float x1, float y1, int maxIterations, int output[], int numThreads) {
    std::vector<std::thread> threads;
    int rowsPerThread = height / numThreads;

    for (int i = 0; i < numThreads; ++i) {
        int startRow = i * rowsPerThread;
        int numRows = (i == numThreads - 1) ? (height - startRow) : rowsPerThread;

        threads.push_back(std::thread(workerThreadStart, startRow, numRows, x0, y0, x1, y1, width, height, maxIterations, output));
    }

    for (auto& t : threads) {
        t.join();
    }
}