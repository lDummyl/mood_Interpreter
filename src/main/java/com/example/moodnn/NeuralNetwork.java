package com.example.moodnn;

import java.util.Arrays;
import java.util.Random;

public class NeuralNetwork {
    private final int inputSize;
    private final int hidden1Size;
    private final int hidden2Size;
    private final int outputSize;

    private final double[][] w1;
    private final double[] b1;
    private final double[][] w2;
    private final double[] b2;
    private final double[][] w3;
    private final double[] b3;

    public NeuralNetwork(int inputSize, int hidden1Size, int hidden2Size, int outputSize, long seed) {
        this.inputSize = inputSize;
        this.hidden1Size = hidden1Size;
        this.hidden2Size = hidden2Size;
        this.outputSize = outputSize;

        Random rnd = new Random(seed);

        this.w1 = initWeights(hidden1Size, inputSize, rnd, Math.sqrt(2.0 / inputSize));
        this.b1 = new double[hidden1Size];

        this.w2 = initWeights(hidden2Size, hidden1Size, rnd, Math.sqrt(2.0 / hidden1Size));
        this.b2 = new double[hidden2Size];

        this.w3 = initWeights(outputSize, hidden2Size, rnd, Math.sqrt(1.0 / hidden2Size));
        this.b3 = new double[outputSize];
    }

    private double[][] initWeights(int out, int in, Random rnd, double scale) {
        double[][] w = new double[out][in];
        for (int i = 0; i < out; i++) {
            for (int j = 0; j < in; j++) {
                w[i][j] = rnd.nextGaussian() * scale;
            }
        }
        return w;
    }

    public double[] predictProba(double[] x) {
        ForwardCache c = forward(x);
        return c.probs;
    }

    public int predictClass(double[] x) {
        double[] probs = predictProba(x);
        int best = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[best]) best = i;
        }
        return best;
    }

    public double trainOne(double[] x, int y, double learningRate) {
        ForwardCache c = forward(x);

        double loss = -Math.log(Math.max(c.probs[y], 1e-12));

        double[] dz3 = Arrays.copyOf(c.probs, c.probs.length);
        dz3[y] -= 1.0;

        double[][] dw3 = outer(dz3, c.a2);
        double[] db3Grad = Arrays.copyOf(dz3, dz3.length);

        double[] da2 = matTVec(w3, dz3);
        double[] dz2 = hadamard(da2, reluDerivative(c.z2));

        double[][] dw2 = outer(dz2, c.a1);
        double[] db2Grad = Arrays.copyOf(dz2, dz2.length);

        double[] da1 = matTVec(w2, dz2);
        double[] dz1 = hadamard(da1, reluDerivative(c.z1));

        double[][] dw1 = outer(dz1, c.x);
        double[] db1Grad = Arrays.copyOf(dz1, dz1.length);

        applyGradients(w3, b3, dw3, db3Grad, learningRate);
        applyGradients(w2, b2, dw2, db2Grad, learningRate);
        applyGradients(w1, b1, dw1, db1Grad, learningRate);

        return loss;
    }

    private ForwardCache forward(double[] x) {
        double[] z1 = add(matVec(w1, x), b1);
        double[] a1 = relu(z1);

        double[] z2 = add(matVec(w2, a1), b2);
        double[] a2 = relu(z2);

        double[] z3 = add(matVec(w3, a2), b3);
        double[] probs = softmax(z3);

        return new ForwardCache(x, z1, a1, z2, a2, z3, probs);
    }

    private void applyGradients(double[][] w, double[] b, double[][] dw, double[] db, double lr) {
        for (int i = 0; i < w.length; i++) {
            for (int j = 0; j < w[i].length; j++) {
                w[i][j] -= lr * dw[i][j];
            }
            b[i] -= lr * db[i];
        }
    }

    private double[] matVec(double[][] w, double[] x) {
        double[] out = new double[w.length];
        for (int i = 0; i < w.length; i++) {
            double sum = 0.0;
            for (int j = 0; j < x.length; j++) {
                sum += w[i][j] * x[j];
            }
            out[i] = sum;
        }
        return out;
    }

    private double[] matTVec(double[][] w, double[] x) {
        double[] out = new double[w[0].length];
        for (int i = 0; i < w.length; i++) {
            for (int j = 0; j < w[i].length; j++) {
                out[j] += w[i][j] * x[i];
            }
        }
        return out;
    }

    private double[][] outer(double[] a, double[] b) {
        double[][] out = new double[a.length][b.length];
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < b.length; j++) {
                out[i][j] = a[i] * b[j];
            }
        }
        return out;
    }

    private double[] add(double[] a, double[] b) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) out[i] = a[i] + b[i];
        return out;
    }

    private double[] relu(double[] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) out[i] = Math.max(0.0, x[i]);
        return out;
    }

    private double[] reluDerivative(double[] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) out[i] = x[i] > 0.0 ? 1.0 : 0.0;
        return out;
    }

    private double[] hadamard(double[] a, double[] b) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) out[i] = a[i] * b[i];
        return out;
    }

    private double[] softmax(double[] logits) {
        double max = Arrays.stream(logits).max().orElse(0.0);
        double sum = 0.0;
        double[] exp = new double[logits.length];

        for (int i = 0; i < logits.length; i++) {
            exp[i] = Math.exp(logits[i] - max);
            sum += exp[i];
        }

        for (int i = 0; i < exp.length; i++) {
            exp[i] /= sum;
        }

        return exp;
    }

    private static class ForwardCache {
        final double[] x;
        final double[] z1;
        final double[] a1;
        final double[] z2;
        final double[] a2;
        final double[] z3;
        final double[] probs;

        ForwardCache(double[] x, double[] z1, double[] a1, double[] z2, double[] a2, double[] z3, double[] probs) {
            this.x = x;
            this.z1 = z1;
            this.a1 = a1;
            this.z2 = z2;
            this.a2 = a2;
            this.z3 = z3;
            this.probs = probs;
        }
    }
}
