module attributes { "simulation.dims" = "ARRAY_0:400x400;ARRAY_1:400;ARRAY_2:400;ARRAY_3:400" } {
    func.func @kernel_ludcmp(%A: memref<?x?xf64>, %b: memref<?xf64>, %y: memref<?xf64>, %x: memref<?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %i = 0 to 400 {
                affine.for %j = 0 to affine_map<(d0) -> (d0)>(%i) {
                    affine.for %k = 0 to affine_map<(d0) -> (d0)>(%j) {
                        %v1 = affine.load %A[%i, %j] : memref<?x?xf64>
                        %v2 = affine.load %A[%i, %k] : memref<?x?xf64>
                        %v3 = affine.load %A[%k, %j] : memref<?x?xf64>
                        affine.store %c0, %A[%i, %j] : memref<?x?xf64>
                    }
                    %v4 = affine.load %A[%i, %j] : memref<?x?xf64>
                    %v5 = affine.load %A[%j, %j] : memref<?x?xf64>
                    affine.store %c0, %A[%i, %j] : memref<?x?xf64>
                }
                affine.for %j = affine_map<(d0) -> (d0)>(%i) to 400 {
                    affine.for %k = 0 to affine_map<(d0) -> (d0)>(%i) {
                        %v6 = affine.load %A[%i, %j] : memref<?x?xf64>
                        %v7 = affine.load %A[%i, %k] : memref<?x?xf64>
                        %v8 = affine.load %A[%k, %j] : memref<?x?xf64>
                        affine.store %c0, %A[%i, %j] : memref<?x?xf64>
                    }
                }
            }
            affine.for %i = 0 to 400 {
                %v9 = affine.load %b[%i] : memref<?xf64>
                affine.store %c0, %y[%i] : memref<?xf64>
                affine.for %j = 0 to affine_map<(d0) -> (d0)>(%i) {
                    %v10 = affine.load %y[%i] : memref<?xf64>
                    %v11 = affine.load %A[%i, %j] : memref<?x?xf64>
                    %v12 = affine.load %y[%j] : memref<?xf64>
                    affine.store %c0, %y[%i] : memref<?xf64>
                }
            }
            affine.for %ir = 0 to 400 {
                %v13 = affine.load %y[399 - %ir] : memref<?xf64>
                affine.store %c0, %x[399 - %ir] : memref<?xf64>
                affine.for %j = affine_map<(d0) -> (400 - d0)>(%ir) to 400 {
                    %v14 = affine.load %x[399 - %ir] : memref<?xf64>
                    %v15 = affine.load %A[399 - %ir, %j] : memref<?x?xf64>
                    %v16 = affine.load %x[%j] : memref<?xf64>
                    affine.store %c0, %x[399 - %ir] : memref<?xf64>
                }
                %v17 = affine.load %x[399 - %ir] : memref<?xf64>
                %v18 = affine.load %A[399 - %ir, 399 - %ir] : memref<?x?xf64>
                affine.store %c0, %x[399 - %ir] : memref<?xf64>
            }
        }
        return
    }
}
