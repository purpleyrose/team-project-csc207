package model;

import entities.ModelConfig;

import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;

/**
 * A model's settings: its architecture, its sizes, and optional notes about how it was trained.
 *
 * @param architecture  "bigram", "mlp" or "transformer"
 * @param vocabSize     number of tokens
 * @param contextLength longest sequence the model handles
 * @param dModel        embedding size (0 if unused)
 * @param nLayers       number of blocks (0 if unused)
 * @param nHeads        attention heads per block (0 if unused)
 * @param dFf           feed-forward hidden size (0 if unused)
 * @param learningRate  learning rate used, if known
 * @param trainSteps    steps trained, if known
 * @param finalLoss     loss at the end of training, if known
 * @param corpusName    description of the training text, if known
 */
public record BasicModelConfig(String architecture, int vocabSize, int contextLength, int dModel,
                               int nLayers, int nHeads, int dFf, OptionalDouble learningRate,
                               OptionalInt trainSteps, OptionalDouble finalLoss,
                               Optional<String> corpusName) implements ModelConfig {

    /**
     * Checks the settings.
     *
     * @throws IllegalArgumentException if the architecture is missing or a size is invalid
     */
    public BasicModelConfig {
        if (architecture == null || architecture.isBlank()) {
            throw new IllegalArgumentException("A model config needs an architecture");
        }
        if (vocabSize <= 0 || contextLength <= 0) {
            throw new IllegalArgumentException("Vocabulary size and context length must be positive, got "
                    + vocabSize + " and " + contextLength);
        }
        if (dModel < 0 || nLayers < 0 || nHeads < 0 || dFf < 0) {
            throw new IllegalArgumentException("Model sizes must not be negative");
        }
        if (nHeads > 0 && dModel % nHeads != 0) {
            throw new IllegalArgumentException("d_model (" + dModel + ") must be divisible by n_heads (" + nHeads + ")");
        }
    }

    /**
     * Creates the settings of a bigram model, which only needs a vocabulary and a context length.
     *
     * @param vocabSize     number of tokens
     * @param contextLength tokens per training window
     * @return the settings
     */
    public static BasicModelConfig bigram(int vocabSize, int contextLength) {
        return new BasicModelConfig("bigram", vocabSize, contextLength, 0, 0, 0, 0,
                OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(), Optional.empty());
    }

    /**
     * Creates the settings of a transformer.
     *
     * @param vocabSize     number of tokens
     * @param contextLength the longest input, in tokens
     * @param dModel        columns in each token's row
     * @param nLayers       number of transformer blocks
     * @param nHeads        attention heads per block; must divide {@code dModel}
     * @param dFf           width of each block's feed-forward hidden layer
     * @return the settings
     * @throws IllegalArgumentException if a size is invalid
     */
    public static BasicModelConfig transformer(int vocabSize, int contextLength, int dModel,
                                               int nLayers, int nHeads, int dFf) {
        if (dModel <= 0 || nLayers <= 0 || nHeads <= 0 || dFf <= 0) {
            throw new IllegalArgumentException("A transformer needs positive d_model, n_layers, n_heads and d_ff");
        }
        return new BasicModelConfig("transformer", vocabSize, contextLength, dModel, nLayers, nHeads, dFf,
                OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(), Optional.empty());
    }

    /**
     * Returns these settings with training notes added.
     *
     * @param rate   the learning rate used
     * @param steps  the steps trained
     * @param loss   the final loss
     * @param corpus a description of the training text
     * @return the updated settings
     */
    public BasicModelConfig withTrainingInfo(double rate, int steps, double loss, String corpus) {
        return new BasicModelConfig(architecture, vocabSize, contextLength, dModel, nLayers, nHeads, dFf,
                OptionalDouble.of(rate), OptionalInt.of(steps), OptionalDouble.of(loss), Optional.ofNullable(corpus));
    }

    @Override public String getArchitecture() { return architecture; }
    @Override public int getVocabSize() { return vocabSize; }
    @Override public int getContextLength() { return contextLength; }
    @Override public int getDModel() { return dModel; }
    @Override public int getNLayers() { return nLayers; }
    @Override public int getNHeads() { return nHeads; }
    @Override public int getDFf() { return dFf; }
    @Override public OptionalDouble getLearningRate() { return learningRate; }
    @Override public OptionalInt getTrainSteps() { return trainSteps; }
    @Override public OptionalDouble getFinalLoss() { return finalLoss; }
    @Override public Optional<String> getCorpusName() { return corpusName; }
}