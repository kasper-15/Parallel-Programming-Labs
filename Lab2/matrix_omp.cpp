#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <random>
#include <omp.h> 

using namespace std;
using namespace std::chrono;

void generateMatrix(int N, string filename) {
    ofstream file(filename);
    file << N << "\n";
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> dis(1.0, 10.0);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file << dis(gen) << (j == N - 1 ? "" : " ");
        }
        file << "\n";
    }
    file.close();
}

vector<vector<double>> readMatrix(string filename, int& N) {
    ifstream file(filename);
    file >> N;
    vector<vector<double>> matrix(N, vector<double>(N));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file >> matrix[i][j];
        }
    }
    file.close();
    return matrix;
}

vector<vector<double>> multiplyOMP(vector<vector<double>>& A, vector<vector<double>>& B, int N) {
    vector<vector<double>> C(N, vector<double>(N, 0.0));

#pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return C;
}

int main(int argc, char* argv[]) {
    int N = 400;
    int threads = 1;

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) threads = atoi(argv[2]);

    omp_set_num_threads(threads);

    cout << "Matrix size: " << N << "x" << N << endl;
    cout << "Threads: " << threads << endl;

    generateMatrix(N, "matrix_A.txt");
    generateMatrix(N, "matrix_B.txt");
    int read_N;
    auto A = readMatrix("matrix_A.txt", read_N);
    auto B = readMatrix("matrix_B.txt", read_N);

    auto start = high_resolution_clock::now();
    auto C = multiplyOMP(A, B, N);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << "Time: " << duration.count() << " ms" << endl;

    return 0;
}