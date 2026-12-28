module {
    func.func @kernel_deriche(%imgIn: memref<?x?xf64>, %y1: memref<?x?xf64>, %y2: memref<?x?xf64>, %imgOut: memref<?x?xf64>, %w: index, %h: index) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %i = 0 to affine_map<()[w] -> (w)>()[%w] {
                affine.for %j = 0 to affine_map<()[h] -> (h)>()[%h] {
                    %v1 = affine.load %imgIn[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %y1[%i, %j] : memref<?x?xf64>
                    %v2 = affine.load %imgIn[%i, %j] : memref<?x?xf64>
                    %v3 = affine.load %y1[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to affine_map<()[w] -> (w)>()[%w] {
                affine.for %jr = 0 to affine_map<()[h] -> (h)>()[%h] {
                    affine.store %c0, %y2[%i, symbol(%h) - 1 - %jr] : memref<?x?xf64>
                    %v4 = affine.load %imgIn[%i, symbol(%h) - 1 - %jr] : memref<?x?xf64>
                    %v5 = affine.load %y2[%i, symbol(%h) - 1 - %jr] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to affine_map<()[w] -> (w)>()[%w] {
                affine.for %j = 0 to affine_map<()[h] -> (h)>()[%h] {
                    %v6 = affine.load %y1[%i, %j] : memref<?x?xf64>
                    %v7 = affine.load %y2[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %imgOut[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %j = 0 to affine_map<()[h] -> (h)>()[%h] {
                affine.for %i = 0 to affine_map<()[w] -> (w)>()[%w] {
                    %v8 = affine.load %imgOut[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %y1[%i, %j] : memref<?x?xf64>
                    %v9 = affine.load %imgOut[%i, %j] : memref<?x?xf64>
                    %v10 = affine.load %y1[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %j = 0 to affine_map<()[h] -> (h)>()[%h] {
                affine.for %ir = 0 to affine_map<()[w] -> (w)>()[%w] {
                    affine.store %c0, %y2[symbol(%w) - 1 - %ir, %j] : memref<?x?xf64>
                    %v11 = affine.load %imgOut[symbol(%w) - 1 - %ir, %j] : memref<?x?xf64>
                    %v12 = affine.load %y2[symbol(%w) - 1 - %ir, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to affine_map<()[w] -> (w)>()[%w] {
                affine.for %j = 0 to affine_map<()[h] -> (h)>()[%h] {
                    %v13 = affine.load %y1[%i, %j] : memref<?x?xf64>
                    %v14 = affine.load %y2[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %imgOut[%i, %j] : memref<?x?xf64>
                }
            }
        }
        return
    }
}
