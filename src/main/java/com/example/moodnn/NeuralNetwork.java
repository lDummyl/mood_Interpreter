package com.example.moodnn;

import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;
import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;

public class NeuralNetwork {
    private final double[][] wInputToH1;
    private final double[] biasH1;
    private final double[][] wH1ToH2;
    private final double[] biasH2;
    private final double[][] wH2ToOutput;
    private final double[] biasOutput;

    public NeuralNetwork(int inputSize, int hidden1Size, int hidden2Size, int outputSize, long seed) {
        Random rnd = new Random(seed);

        this.wInputToH1 = initWeights(hidden1Size, inputSize, rnd, Math.sqrt(2.0 / inputSize));
        this.biasH1 = new double[hidden1Size];

        this.wH1ToH2 = initWeights(hidden2Size, hidden1Size, rnd, Math.sqrt(2.0 / hidden1Size));
        this.biasH2 = new double[hidden2Size];

        this.wH2ToOutput = initWeights(outputSize, hidden2Size, rnd, Math.sqrt(1.0 / hidden2Size));
        this.biasOutput = new double[outputSize];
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

        double[] outputGrad = Arrays.copyOf(c.probs, c.probs.length);
        outputGrad[y] -= 1.0;

        double[][] gradWOut = outer(outputGrad, c.actH2);
        double[] gradBOut = Arrays.copyOf(outputGrad, outputGrad.length);

        double[] actH2Grad = matTVec(wH2ToOutput, outputGrad);
        double[] h2Grad = hadamard(actH2Grad, reluDerivative(c.preActH2));

        double[][] gradWH2 = outer(h2Grad, c.actH1);
        double[] gradBH2 = Arrays.copyOf(h2Grad, h2Grad.length);

        double[] actH1Grad = matTVec(wH1ToH2, h2Grad);
        double[] h1Grad = hadamard(actH1Grad, reluDerivative(c.preActH1));

        double[][] gradWH1 = outer(h1Grad, c.x);
        double[] gradBH1 = Arrays.copyOf(h1Grad, h1Grad.length);

        applyGradients(wH2ToOutput, biasOutput, gradWOut, gradBOut, learningRate);
        applyGradients(wH1ToH2, biasH2, gradWH2, gradBH2, learningRate);
        applyGradients(wInputToH1, biasH1, gradWH1, gradBH1, learningRate);

        return loss;
    }

    private ForwardCache forward(double[] x) {
        double[] preActH1 = add(matVec(wInputToH1, x), biasH1);
        double[] actH1 = relu(preActH1);

        double[] preActH2 = add(matVec(wH1ToH2, actH1), biasH2);
        double[] actH2 = relu(preActH2);

        double[] preActOut = add(matVec(wH2ToOutput, actH2), biasOutput);
        double[] probs = softmax(preActOut);

        return new ForwardCache(x, preActH1, actH1, preActH2, actH2, preActOut, probs);
    }

    private void applyGradients(double[][] w, double[] b, double[][] dw, double[] db, double lr) {
        IntStream.range(0, w.length).parallel().forEach(i -> {
            for (int j = 0; j < w[i].length; j++) {
                w[i][j] -= lr * dw[i][j];
            }
            b[i] -= lr * db[i];
        });
    }

    private double[] matVec(double[][] w, double[] x) {
        return IntStream.range(0, w.length).parallel()
                .mapToDouble(i -> {
                    double sum = 0.0;
                    for (int j = 0; j < x.length; j++) {
                        sum += w[i][j] * x[j];
                    }
                    return sum;
                })
                .toArray();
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
        return IntStream.range(0, a.length).parallel()
                .mapToObj(i -> {
                    double[] row = new double[b.length];
                    for (int j = 0; j < b.length; j++) {
                        row[j] = a[i] * b[j];
                    }
                    return row;
                })
                .toArray(double[][]::new);
    }

    private double[] add(double[] a, double[] b) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] + b[i];
        }
        return out;
    }

    private double[] relu(double[] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = Math.max(0.0, x[i]);
        }
        return out;
    }

    private double[] reluDerivative(double[] x) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = x[i] > 0.0 ? 1.0 : 0.0;
        }
        return out;
    }

    private double[] hadamard(double[] a, double[] b) {
        double[] out = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] * b[i];
        }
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

    public void save(Path file) throws IOException {
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(file)))) {
            out.writeInt(wInputToH1.length);
            out.writeInt(wInputToH1[0].length);
            out.writeInt(wH1ToH2.length);
            out.writeInt(wH1ToH2[0].length);
            out.writeInt(wH2ToOutput.length);
            out.writeInt(wH2ToOutput[0].length);

            writeMatrix(out, wInputToH1);
            writeVector(out, biasH1);
            writeMatrix(out, wH1ToH2);
            writeVector(out, biasH2);
            writeMatrix(out, wH2ToOutput);
            writeVector(out, biasOutput);
        }
    }

    public static NeuralNetwork load(Path file) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(file)))) {
            int h1 = in.readInt();
            int inSize = in.readInt();
            int h2 = in.readInt();
            int h1Size = in.readInt();
            int outSize = in.readInt();
            int h2Size = in.readInt();

            double[][] w1 = readMatrix(in, h1, inSize);
            double[] b1 = readVector(in, h1);
            double[][] w2 = readMatrix(in, h2, h1Size);
            double[] b2 = readVector(in, h2);
            double[][] w3 = readMatrix(in, outSize, h2Size);
            double[] b3 = readVector(in, outSize);

            return new NeuralNetwork(w1, b1, w2, b2, w3, b3);
        }
    }

    private NeuralNetwork(double[][] w1, double[] b1, double[][] w2, double[] b2, double[][] w3, double[] b3) {
        this.wInputToH1 = w1;
        this.biasH1 = b1;
        this.wH1ToH2 = w2;
        this.biasH2 = b2;
        this.wH2ToOutput = w3;
        this.biasOutput = b3;
    }

    private static void writeMatrix(DataOutputStream out, double[][] m) throws IOException {
        for (double[] row : m) writeVector(out, row);
    }

    private static void writeVector(DataOutputStream out, double[] v) throws IOException {
        for (double d : v) out.writeDouble(d);
    }

    private static double[][] readMatrix(DataInputStream in, int rows, int cols) throws IOException {
        double[][] m = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            m[i] = readVector(in, cols);
        }
        return m;
    }

    private static double[] readVector(DataInputStream in, int len) throws IOException {
        double[] v = new double[len];
        for (int i = 0; i < len; i++) {
            v[i] = in.readDouble();
        }
        return v;
    }

    private static class ForwardCache {
        final double[] x;
        final double[] preActH1;
        final double[] actH1;
        final double[] preActH2;
        final double[] actH2;
        final double[] preActOut;
        final double[] probs;

        ForwardCache(double[] x, double[] preActH1, double[] actH1,
                     double[] preActH2, double[] actH2,
                     double[] preActOut, double[] probs) {
            this.x = x;
            this.preActH1 = preActH1;
            this.actH1 = actH1;
            this.preActH2 = preActH2;
            this.actH2 = actH2;
            this.preActOut = preActOut;
            this.probs = probs;
        }
    }
}
