module {
    func.func @kernel_ludcmp(%A: memref<?x?xf64>, %b: memref<?xf64>, %y: memref<?xf64>, %x: memref<?xf64>, %n: index) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %i = 0 to affine_map<()[n] -> (n)>()[%n] {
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
                affine.for %j = affine_map<(d0) -> (d0)>(%i) to affine_map<()[n] -> (n)>()[%n] {
                    affine.for %k = 0 to affine_map<(d0) -> (d0)>(%i) {
                        %v6 = affine.load %A[%i, %j] : memref<?x?xf64>
                        %v7 = affine.load %A[%i, %k] : memref<?x?xf64>
                        %v8 = affine.load %A[%k, %j] : memref<?x?xf64>
                        affine.store %c0, %A[%i, %j] : memref<?x?xf64>
                    }
                }
            }
            affine.for %i = 0 to affine_map<()[n] -> (n)>()[%n] {
                %v9 = affine.load %b[%i] : memref<?xf64>
                affine.store %c0, %y[%i] : memref<?xf64>
                affine.for %j = 0 to affine_map<(d0) -> (d0)>(%i) {
                    %v10 = affine.load %y[%i] : memref<?xf64>
                    %v11 = affine.load %A[%i, %j] : memref<?x?xf64>
                    %v12 = affine.load %y[%j] : memref<?xf64>
                    affine.store %c0, %y[%i] : memref<?xf64>
                }
            }
            affine.for %ir = 0 to affine_map<()[n] -> (n)>()[%n] {
                %v13 = affine.load %y[symbol(%n) - 1 - %ir] : memref<?xf64>
                affine.store %c0, %x[symbol(%n) - 1 - %ir] : memref<?xf64>
                affine.for %j = affine_map<(d0)[n] -> (n - d0)>(%ir)[%n] to affine_map<()[n] -> (n)>()[%n] {
                    %v14 = affine.load %x[symbol(%n) - 1 - %ir] : memref<?xf64>
                    %v15 = affine.load %A[symbol(%n) - 1 - %ir, %j] : memref<?x?xf64>
                    %v16 = affine.load %x[%j] : memref<?xf64>
                    affine.store %c0, %x[symbol(%n) - 1 - %ir] : memref<?xf64>
                }
                %v17 = affine.load %x[symbol(%n) - 1 - %ir] : memref<?xf64>
                %v18 = affine.load %A[symbol(%n) - 1 - %ir, symbol(%n) - 1 - %ir] : memref<?x?xf64>
                affine.store %c0, %x[symbol(%n) - 1 - %ir] : memref<?xf64>
            }
        }
        return
    }
}
