// Tensor regression network contraction, stepwise   (tensor_regression_network_pattern.c)
module attributes { "simulation.dims" = "ARRAY_0:16x16;ARRAY_1:16x16x16x16x16;ARRAY_2:16x16;ARRAY_3:16x16x16x16x16;ARRAY_4:16x16;ARRAY_5:16x16x16x16x16;ARRAY_6:16x16;ARRAY_7:16x16x16x16x16;ARRAY_8:16x16;ARRAY_9:16x16x16x16x16;ARRAY_10:16x16x16x16x16;ARRAY_11:16x16;ARRAY_12:16x16x16x16x16" } {
  func.func @kernel_tensor_regression_network_pattern_opt(
      %X: memref<16x16x16x16x16xf64>, %Y: memref<16x16x16x16x16xf64>,
      %M1: memref<16x16xf64>, %M2: memref<16x16xf64>, %M3: memref<16x16xf64>,
      %M4: memref<16x16xf64>, %M5: memref<16x16xf64>,
      %tmp1: memref<16x16x16x16x16xf64>, %tmp2: memref<16x16x16x16x16xf64>,
      %tmp3: memref<16x16x16x16x16xf64>, %tmp4: memref<16x16x16x16x16xf64>,
      %Y1: memref<16x16x16x16x16xf64>, %result: memref<16x16xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // Initialize result
      affine.for %a = 0 to 16 {
        affine.for %k = 0 to 16 {
          affine.store %c0, %result[%a, %k] : memref<16x16xf64>
        }
      }
      // Contract M1[b,f]
      affine.for %a = 0 to 16 {
        affine.for %f = 0 to 16 {
          affine.for %c = 0 to 16 {
            affine.for %d = 0 to 16 {
              affine.for %e = 0 to 16 {
                %s = affine.for %b = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                  %x = affine.load %X[%a, %b, %c, %d, %e] : memref<16x16x16x16x16xf64>
                  %m = affine.load %M1[%b, %f] : memref<16x16xf64>
                  %p = arith.mulf %x, %m : f64
                  %n = arith.addf %acc, %p : f64
                  affine.yield %n : f64
                }
                affine.store %s, %tmp1[%a, %f, %c, %d, %e] : memref<16x16x16x16x16xf64>
              }
            }
          }
        }
      }
      // Contract M2[c,g]
      affine.for %a = 0 to 16 {
        affine.for %f = 0 to 16 {
          affine.for %g = 0 to 16 {
            affine.for %d = 0 to 16 {
              affine.for %e = 0 to 16 {
                %s = affine.for %c = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                  %x = affine.load %tmp1[%a, %f, %c, %d, %e] : memref<16x16x16x16x16xf64>
                  %m = affine.load %M2[%c, %g] : memref<16x16xf64>
                  %p = arith.mulf %x, %m : f64
                  %n = arith.addf %acc, %p : f64
                  affine.yield %n : f64
                }
                affine.store %s, %tmp2[%a, %f, %g, %d, %e] : memref<16x16x16x16x16xf64>
              }
            }
          }
        }
      }
      // Contract M3[d,h]
      affine.for %a = 0 to 16 {
        affine.for %f = 0 to 16 {
          affine.for %g = 0 to 16 {
            affine.for %h = 0 to 16 {
              affine.for %e = 0 to 16 {
                %s = affine.for %d = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                  %x = affine.load %tmp2[%a, %f, %g, %d, %e] : memref<16x16x16x16x16xf64>
                  %m = affine.load %M3[%d, %h] : memref<16x16xf64>
                  %p = arith.mulf %x, %m : f64
                  %n = arith.addf %acc, %p : f64
                  affine.yield %n : f64
                }
                affine.store %s, %tmp3[%a, %f, %g, %h, %e] : memref<16x16x16x16x16xf64>
              }
            }
          }
        }
      }
      // Contract M4[e,i]
      affine.for %a = 0 to 16 {
        affine.for %f = 0 to 16 {
          affine.for %g = 0 to 16 {
            affine.for %h = 0 to 16 {
              affine.for %i = 0 to 16 {
                %s = affine.for %e = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                  %x = affine.load %tmp3[%a, %f, %g, %h, %e] : memref<16x16x16x16x16xf64>
                  %m = affine.load %M4[%e, %i] : memref<16x16xf64>
                  %p = arith.mulf %x, %m : f64
                  %n = arith.addf %acc, %p : f64
                  affine.yield %n : f64
                }
                affine.store %s, %tmp4[%a, %f, %g, %h, %i] : memref<16x16x16x16x16xf64>
              }
            }
          }
        }
      }
      // Pre-contract Y with M5[k,j]
      affine.for %f = 0 to 16 {
        affine.for %g = 0 to 16 {
          affine.for %h = 0 to 16 {
            affine.for %i = 0 to 16 {
              affine.for %k = 0 to 16 {
                %s = affine.for %j = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                  %x = affine.load %Y[%f, %g, %h, %i, %j] : memref<16x16x16x16x16xf64>
                  %m = affine.load %M5[%k, %j] : memref<16x16xf64>
                  %p = arith.mulf %x, %m : f64
                  %n = arith.addf %acc, %p : f64
                  affine.yield %n : f64
                }
                affine.store %s, %Y1[%f, %g, %h, %i, %k] : memref<16x16x16x16x16xf64>
              }
            }
          }
        }
      }
      // Final contraction over f,g,h,i
      affine.for %a = 0 to 16 {
        affine.for %k = 0 to 16 {
          %s = affine.for %f = 0 to 16 iter_args(%acc0 = %c0) -> (f64) {
            %s1 = affine.for %g = 0 to 16 iter_args(%acc1 = %acc0) -> (f64) {
              %s2 = affine.for %h = 0 to 16 iter_args(%acc2 = %acc1) -> (f64) {
                %s3 = affine.for %i = 0 to 16 iter_args(%acc3 = %acc2) -> (f64) {
                  %x = affine.load %tmp4[%a, %f, %g, %h, %i] : memref<16x16x16x16x16xf64>
                  %y = affine.load %Y1[%f, %g, %h, %i, %k] : memref<16x16x16x16x16xf64>
                  %p = arith.mulf %x, %y : f64
                  %n = arith.addf %acc3, %p : f64
                  affine.yield %n : f64
                }
                affine.yield %s3 : f64
              }
              affine.yield %s2 : f64
            }
            affine.yield %s1 : f64
          }
          affine.store %s, %result[%a, %k] : memref<16x16xf64>
        }
      }
    }
    func.return
  }
}
