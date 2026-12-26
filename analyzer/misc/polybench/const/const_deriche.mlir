module attributes { "simulation.dims" = "ARRAY_0:720x480;ARRAY_1:720x480;ARRAY_2:720x480;ARRAY_3:720x480" } {
    func.func @kernel_deriche(%imgIn: memref<?x?xf64>, %y1: memref<?x?xf64>, %y2: memref<?x?xf64>, %imgOut: memref<?x?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            affine.for %i = 0 to 720 {
                affine.for %j = 0 to 480 {
                    %v1 = affine.load %imgIn[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %y1[%i, %j] : memref<?x?xf64>
                    %v2 = affine.load %imgIn[%i, %j] : memref<?x?xf64>
                    %v3 = affine.load %y1[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to 720 {
                affine.for %jr = 0 to 480 {
                    affine.store %c0, %y2[%i, 479 - %jr] : memref<?x?xf64>
                    %v4 = affine.load %imgIn[%i, 479 - %jr] : memref<?x?xf64>
                    %v5 = affine.load %y2[%i, 479 - %jr] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to 720 {
                affine.for %j = 0 to 480 {
                    %v6 = affine.load %y1[%i, %j] : memref<?x?xf64>
                    %v7 = affine.load %y2[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %imgOut[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %j = 0 to 480 {
                affine.for %i = 0 to 720 {
                    %v8 = affine.load %imgOut[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %y1[%i, %j] : memref<?x?xf64>
                    %v9 = affine.load %imgOut[%i, %j] : memref<?x?xf64>
                    %v10 = affine.load %y1[%i, %j] : memref<?x?xf64>
                }
            }
            affine.for %j = 0 to 480 {
                affine.for %ir = 0 to 720 {
                    affine.store %c0, %y2[719 - %ir, %j] : memref<?x?xf64>
                    %v11 = affine.load %imgOut[719 - %ir, %j] : memref<?x?xf64>
                    %v12 = affine.load %y2[719 - %ir, %j] : memref<?x?xf64>
                }
            }
            affine.for %i = 0 to 720 {
                affine.for %j = 0 to 480 {
                    %v13 = affine.load %y1[%i, %j] : memref<?x?xf64>
                    %v14 = affine.load %y2[%i, %j] : memref<?x?xf64>
                    affine.store %c0, %imgOut[%i, %j] : memref<?x?xf64>
                }
            }
        }
        return
    }
}
