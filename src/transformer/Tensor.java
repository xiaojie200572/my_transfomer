package transformer;

import java.lang.classfile.instruction.ConstantInstruction.ArgumentConstantInstruction;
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
    this.size = this.sizeCul(shape);

    this.shape = new int[shape.length];
    for (int i = 0; i < shape.length; i++) {
      this.shape[i] = shape[i];
    }
    this.data = new float[size];
    this.grade = null;
  }

  public Tensor(float[] data, int... shape) {
    this.size = this.sizeCul(shape);
    this.shape = new int[shape.length];
    for (int i = 0; i < shape.length; i++) {
      this.shape[i] = shape[i];
    }
    this.data = data;
    this.grade = null;
  }

  /**
   * 显示初始化全零tensor
   */
  public static Tensor zeros(int... shape) {
    return new Tensor(shape);
  }

  /**
   * data共享，shape不一致
   *
   * @param shape
   * @return
   */
  public Tensor reshape(int... shape) {
    int flag = 1;
    for (int i : shape) {
      flag *= i;
    }
    if (flag != this.size) {
      throw new IllegalArgumentException(
          "大小不一致!");
    }
    Tensor viewTensor = new Tensor(this.data, shape);
    return viewTensor;
  }

  /**
   * 置零grade
   */
  public void zeroGrade() {
    if (this.grade == null)
      grade = new float[this.size];
    else
      Arrays.fill(this.grade, 0.00f);
  }

  public String describe() {
    StringBuilder out = new StringBuilder();
    out.append("shape:");
    for (int d : this.shape) {
      out.append(d + " ");
    }
    out.append("\n");
    out.append("前八个元素:");
    for (int i = 0; i < this.size; i++) {
      if (i == 8)
        break;
      out.append(data[i] + "  ");
    }
    out.append("\n");
    float min = Float.MAX_VALUE, max = Float.MIN_NORMAL, mean = 0;

    for (float num : this.data) {
      min = Math.min(min, num);
      max = Math.max(max, num);
      mean += num;
    }
    mean /= this.size;
    out.append("min:" + min + " " + "max:" + max + " " + "mean:" + mean + "\n");
    return out.toString();
  }

  @Override
  public String toString() {
    return describe();
  }

  /**
   *
   * 更改随机数种子
   *
   * @param num
   */
  public static void seed(Long num) {
    random = new Random(num);
  }

  /**
   * 生成符合高斯分布tensor
   *
   * @param scale
   * @param shape
   * @return
   */
  public static Tensor randn(float scale, int... shape) {
    Tensor tensor = new Tensor(shape);
    for (int i = 0; i < tensor.data.length; i++) {
      tensor.data[i] = (float) (random.nextGaussian() * scale);
    }
    return tensor;
  }

  /**
   * 设置idx为v
   *
   * @param v
   * @param idx
   */
  public void set(float v, int... idx) {
    data[flatIndex(idx)] = v;
  }

  /**
   * 获取某处data值
   *
   * @param idx
   * @return
   */
  public float get(int... idx) {
    return data[flatIndex(idx)];
  }

  /**
   *
   * level_i 指维度
   * level_i_val*cnt(level_i-1)+level_i-1_val*cnt(level_i-2)+...+level_n_val*1
   * cnt(level_i) = shape[i+1]*shape[i+2]*...*shape[n-1]
   *
   * @param idx
   * @return 只返回求得索引
   */
  public int flatIndex(int... idx) {

    if (idx.length != this.shape.length) {
      throw new IllegalArgumentException(
          String.format("维度数量不匹配：期望 %d 维，实际 %d 维", this.shape.length, idx.length));
    }

    int[] num = new int[this.shape.length];// shape的后缀积，num[i]表示shape[i+1]*...*shape[n-1],即i维度下有多少个元素
    num[this.shape.length - 1] = 1;// 最后一个维度下就是一个元素

    for (int i = this.shape.length - 2; i >= 0; i--) {
      num[i] = this.shape[i + 1] * num[i + 1];
    }

    int index = 0;
    for (int i = 0; i < this.shape.length; i++) {
      if (idx[i] >= shape[i]) {
        throw new IndexOutOfBoundsException(
            String.format("第 %d 维数组越界，最大值 %d", i, shape[i]));
      }
      index += (idx[i] * num[i]);
    }

    return index;
  }

  /**
   * 计算size
   * 与计划不同，我们用size代替size（），sizeCul计算size
   *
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

/*
 * {
 * {
 * [2,3,4],
 * [3,4,5],
 * },
 * {
 * [2,3,4],
 * [3,4,5],
 * },
 * }
 *
 *
 */