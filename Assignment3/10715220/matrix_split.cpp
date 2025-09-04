#include "matrix_split.hpp"

la::dense_matrix la::split_cols(const la::dense_matrix& A){
    la::dense_matrix B (A.columns(), A.rows(), 0.0);
    B = A.transposed();
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    unsigned rows = B.rows();
    unsigned columns = B.columns();
    MPI_Bcast(&rows, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    MPI_Bcast(&columns, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    unsigned local_rows = rows/size;
    unsigned local_columns = columns;
    la::dense_matrix local_B(local_rows, local_columns);
    MPI_Scatter(B.data(), local_rows * columns, MPI_DOUBLE, local_B.data(), local_rows * columns, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return local_B.transposed();
}