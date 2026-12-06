#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <random>

using namespace std;
using namespace std::chrono;

void generateAndSaveMatrix(int N, const string& filename) {
    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Error opening file: " << filename << endl;
        return;
    }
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
    cout << "Matrix saved to " << filename << endl;
}

vector<vector<double>> readMatrix(const string& filename, int& N) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error opening file: " << filename << endl;
        exit(1);
    }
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

void saveMatrix(vector<vector<double>>& matrix, int N, string filename) {
    ofstream file(filename);
    file << N << "\n";  // <--- ДОБАВИТЬ ЭТУ СТРОКУ
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file << matrix[i][j] << (j == N - 1 ? "" : " ");
        }
        file << "\n";
    }
    file.close();
}

vector<vector<double>> multiplyMatrices(const vector<vector<double>>& A, const vector<vector<double>>& B, int N) {
    vector<vector<double>> C(N, vector<double>(N, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return C;
}

int main() {
    int N = 400;
    cout << "Generating matrices " << N << "x" << N << "..." << endl;
    generateAndSaveMatrix(N, "matrix_A.txt");
    generateAndSaveMatrix(N, "matrix_B.txt");

    int read_N;
    auto A = readMatrix("matrix_A.txt", read_N);
    auto B = readMatrix("matrix_B.txt", read_N);

    cout << "Multiplication started..." << endl;
    auto start = high_resolution_clock::now();
    auto C = multiplyMatrices(A, B, N);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << "Time: " << duration.count() << " ms" << endl;

    saveMatrix(C, N, "result_C.txt");
    return 0;
}