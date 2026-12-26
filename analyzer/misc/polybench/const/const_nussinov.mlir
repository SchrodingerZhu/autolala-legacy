module attributes { "simulation.dims" = "ARRAY_0:500x500;ARRAY_1:500" } {
    func.func @kernel_nussinov(%table: memref<?x?xf64>, %seq: memref<?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %ir = 1 to 500 {
                affine.for %j = affine_map<(d0) -> (500 - d0)>(%ir) to affine_map<(d0) -> (501 - d0)>(%ir) {
                    %v1 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                    %v2 = affine.load %table[499 - %ir, %j - 1] : memref<?x?xf64>
                    affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                    %v3 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                    %v4 = affine.load %table[499 - %ir + 1, %j] : memref<?x?xf64>
                    affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                    %v5 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                    %v6 = affine.load %table[499 - %ir + 1, %j - 1] : memref<?x?xf64>
                    affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                }
                affine.for %j = affine_map<(d0) -> (501 - d0)>(%ir) to 500 {
                    %v7 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                    %v8 = affine.load %table[499 - %ir, %j - 1] : memref<?x?xf64>
                    affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                    %v9 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                    %v10 = affine.load %table[499 - %ir + 1, %j] : memref<?x?xf64>
                    affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                    %v11 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                    %v12 = affine.load %table[499 - %ir + 1, %j - 1] : memref<?x?xf64>
                    %v13 = affine.load %seq[499 - %ir] : memref<?xf64>
                    %v14 = affine.load %seq[%j] : memref<?xf64>
                    affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                    affine.for %k = affine_map<(d0) -> (500 - d0)>(%ir) to affine_map<(d0) -> (d0)>(%j) {
                        %v15 = affine.load %table[499 - %ir, %j] : memref<?x?xf64>
                        %v16 = affine.load %table[499 - %ir, %k] : memref<?x?xf64>
                        %v17 = affine.load %table[%k + 1, %j] : memref<?x?xf64>
                        affine.store %c0, %table[499 - %ir, %j] : memref<?x?xf64>
                    }
                }
            }
        }
        return
    }
}
