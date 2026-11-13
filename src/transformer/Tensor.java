package transformer;

import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;

/**
 *
 * 张量
 * Tensor
 */
public class Tensor {
  public int size;
  public final int[] shape;// 各维度大小
  public final float[] data;// A*B*C*D...大小的真实数值数组
  public float[] grade;// 梯度
  public static Random random;

  static {
    random = new Random();
  }

  /**
   * 默认初始化构造器
   */
  public Tensor(int... shape) {
    int size = this.sizeCul(shape);
    this.shape = new int[size];
    Arrays.fill(this.shape, 0);
    this.data = new float[size];
    this.grade = null;
  }



  /**
   * 显示初始化全零tensor
   */
  public static Tensor zeros(int... shape) {
    return new Tensor(shape);
  }


  /**
   * 置零grade
   */
  public void zeroGrade() {
    Arrays.fill(this.grade, 0.00f);
  }



  /**
   *
   * 更改随机数种子
   * @param num
   */
  public static void seed(Long num){
    random = new Random(num);
  }


  /**
   * 生成符合高斯分布tensor
   * @param scale
   * @param shape
   * @return
   */
  public static Tensor randn(float scale, int... shape) {
    Tensor tensor = new Tensor(shape);
    for (float num : tensor.data) {
      num = (float) (random.nextGaussian() * scale);
    }
    return tensor;
  }



  /**
   * 计算size
   * @param shape
   * @return
   */
  private static int sizeCul(int[] shape) {
    int size = 1;
    for (int num : shape) {
      size *= num;
    }
    return size;
  }

}
