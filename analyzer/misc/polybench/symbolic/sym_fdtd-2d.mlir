module {
    func.func @kernel_fdtd_2d(%fict: memref<?xf64>, %ey: memref<?x?xf64>, %hz: memref<?x?xf64>, %ex: memref<?x?xf64>, %nx: index, %ny: index) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            // All time steps have the same accesses, and the analysis repeats the program. Thus one
            // time step is sufficient. Only %fict has a different element in each step.
            affine.for %j = 0 to affine_map<()[ny] -> (ny)>()[%ny] {
                %v1 = affine.load %fict[0] : memref<?xf64>
                affine.store %c0, %ey[0, %j] : memref<?x?xf64>
            }
            affine.for %i = 1 to affine_map<()[nx] -> (nx)>()[%nx] {
                affine.for %j = 0 to affine_map<()[ny] -> (ny)>()[%ny] {
                    %v2 = affine.load %ey[%i, %j] : memref<?x?xf64>
                    %v3 = affine.load %hz[%i, %j] : memref<?x?xf64>
                    %v4 = affine.load %hz[%i - 1, %j] : memref<?x?xf64>
                    affine.store %c0, %ey[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to affine_map<()[nx] -> (nx)>()[%nx] {
                affine.for %j = 1 to affine_map<()[ny] -> (ny)>()[%ny] {
                    %v5 = affine.load %ex[%i, %j] : memref<?x?xf64>
                    %v6 = affine.load %hz[%i, %j] : memref<?x?xf64>
                    %v7 = affine.load %hz[%i, %j - 1] : memref<?x?xf64>
                    affine.store %c0, %ex[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to affine_map<()[nx] -> (nx - 1)>()[%nx] {
                affine.for %j = 0 to affine_map<()[ny] -> (ny - 1)>()[%ny] {
                    %v8 = affine.load %hz[%i, %j] : memref<?x?xf64>
                    %v9 = affine.load %ex[%i, %j + 1] : memref<?x?xf64>
                    %v10 = affine.load %ex[%i, %j] : memref<?x?xf64>
                    %v11 = affine.load %ey[%i + 1, %j] : memref<?x?xf64>
                    %v12 = affine.load %ey[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %hz[%i, %j] : memref<?x?xf64>
                }
            }
        }
        return
    }
}
