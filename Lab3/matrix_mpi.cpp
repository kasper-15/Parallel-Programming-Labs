#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <random>
#include <mpi.h>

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

void saveMatrix(vector<vector<double>>& matrix, int N, string filename) {
    ofstream file(filename);
    file << N << "\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file << matrix[i][j] << (j == N - 1 ? "" : " ");
        }
        file << "\n";
    }
    file.close();
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 800;
    if (argc > 1) N = atoi(argv[1]);

    if (rank == 0) {
        generateMatrix(N, "matrix_A.txt");
        generateMatrix(N, "matrix_B.txt");
    }
    MPI_Barrier(MPI_COMM_WORLD);

    int read_N;
    vector<vector<double>> A, B;
    if (rank == 0) {
        A = readMatrix("matrix_A.txt", read_N);
        B = readMatrix("matrix_B.txt", read_N);
    }
    else {
        A.resize(N, vector<double>(N));
        B.resize(N, vector<double>(N));
    }

    for (int i = 0; i < N; ++i) {
        MPI_Bcast(B[i].data(), N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    int rows_per_proc = N / size;
    int remainder = N % size;
    int start_row = rank * rows_per_proc + min(rank, remainder);
    int end_row = start_row + rows_per_proc + (rank < remainder ? 1 : 0);
    int local_rows = end_row - start_row;

    if (rank == 0) {
        for (int i = 1; i < size; ++i) {
            int p_start = i * rows_per_proc + min(i, remainder);
            int p_rows = rows_per_proc + (i < remainder ? 1 : 0);
            MPI_Send(&A[p_start][0], p_rows * N, MPI_DOUBLE, i, 0, MPI_COMM_WORLD);
        }
    }
    else {
        A.resize(local_rows, vector<double>(N));
        MPI_Recv(&A[0][0], local_rows * N, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    double start_time = MPI_Wtime();

    vector<vector<double>> C(local_rows, vector<double>(N, 0.0));
    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }

    if (rank == 0) {
        vector<vector<double>> C_full(N, vector<double>(N, 0.0));
        for (int i = 0; i < local_rows; ++i) {
            for (int j = 0; j < N; ++j) {
                C_full[start_row + i][j] = C[i][j];
            }
        }
        for (int i = 1; i < size; ++i) {
            int p_start = i * rows_per_proc + min(i, remainder);
            int p_rows = rows_per_proc + (i < remainder ? 1 : 0);
            vector<double> temp(p_rows * N);
            MPI_Recv(temp.data(), p_rows * N, MPI_DOUBLE, i, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int r = 0; r < p_rows; ++r) {
                for (int c = 0; c < N; ++c) {
                    C_full[p_start + r][c] = temp[r * N + c];
                }
            }
        }

        double end_time = MPI_Wtime();
        cout << "Time: " << (end_time - start_time) * 1000 << " ms" << endl;
        saveMatrix(C_full, N, "result_C.txt");
    }
    else {
        MPI_Send(&C[0][0], local_rows * N, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}