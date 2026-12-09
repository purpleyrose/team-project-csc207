package model;

import entities.ModelConfig;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;

/**
 * A model's settings: its architecture, its sizes, and optional notes about how it was
 * trained.
 *
 * @param architecture  "bigram", "mlp" or "transformer"
 * @param vocabSize     number of tokens
 * @param contextLength longest sequence the model handles
 * @param modelDim        embedding size (0 if unused)
 * @param numLayers       number of blocks (0 if unused)
 * @param numHeads        attention heads per block (0 if unused)
 * @param feedForwardDim           feed-forward hidden size (0 if unused)
 * @param learningRate  learning rate used, if known
 * @param trainSteps    steps trained, if known
 * @param finalLoss     loss at the end of training, if known
 * @param corpusName    description of the training text, if known
 */
public record BasicModelConfig(String architecture, int vocabSize, int contextLength,
                               int modelDim, int numLayers, int numHeads, int feedForwardDim,
                               OptionalDouble learningRate, OptionalInt trainSteps,
                               OptionalDouble finalLoss, Optional<String> corpusName)
        implements ModelConfig {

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
            throw new IllegalArgumentException(
                    "Vocabulary size and context length must be positive, got " + vocabSize
                    + " and " + contextLength);
        }
        if (modelDim < 0 || numLayers < 0 || numHeads < 0 || feedForwardDim < 0) {
            throw new IllegalArgumentException("Model sizes must not be negative");
        }
        if (numHeads > 0 && modelDim % numHeads != 0) {
            throw new IllegalArgumentException("d_model (" + modelDim
                    + ") must be divisible by n_heads (" + numHeads + ")");
        }
    }

    /**
     * Creates the settings of a bigram model, which only needs a vocabulary and a context
     * length.
     *
     * @param vocabSize     number of tokens
     * @param contextLength tokens per training window
     * @return the settings
     */
    public static BasicModelConfig bigram(int vocabSize, int contextLength) {
        return new BasicModelConfig("bigram", vocabSize, contextLength, 0, 0, 0, 0,
                OptionalDouble.empty(), OptionalInt.empty(), OptionalDouble.empty(),
                Optional.empty());
    }

    /**
     * Creates the settings of a transformer.
     *
     * @param vocabSize     number of tokens
     * @param contextLength the longest input, in tokens
     * @param modelDim        columns in each token's row
     * @param numLayers       number of transformer blocks
     * @param numHeads        attention heads per block; must divide {@code modelDim}
     * @param feedForwardDim           width of each block's feed-forward hidden layer
     * @return the settings
     * @throws IllegalArgumentException if a size is invalid
     */
    public static BasicModelConfig transformer(int vocabSize, int contextLength, int modelDim,
                                               int numLayers, int numHeads, int feedForwardDim) {
        if (modelDim <= 0 || numLayers <= 0 || numHeads <= 0 || feedForwardDim <= 0) {
            throw new IllegalArgumentException(
                    "A transformer needs positive d_model, n_layers, n_heads and d_ff");
        }
        return new BasicModelConfig("transformer", vocabSize, contextLength, modelDim, numLayers,
                numHeads, feedForwardDim, OptionalDouble.empty(), OptionalInt.empty(),
                OptionalDouble.empty(), Optional.empty());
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
        return new BasicModelConfig(architecture, vocabSize, contextLength, modelDim, numLayers,
                numHeads, feedForwardDim, OptionalDouble.of(rate), OptionalInt.of(steps),
                OptionalDouble.of(loss), Optional.ofNullable(corpus));
    }

    @Override
    public String getArchitecture() {
        return architecture;
    }

    @Override
    public int getVocabSize() {
        return vocabSize;
    }

    @Override
    public int getContextLength() {
        return contextLength;
    }

    @Override
    public int getModelDim() {
        return modelDim;
    }

    @Override
    public int getNumLayers() {
        return numLayers;
    }

    @Override
    public int getNumHeads() {
        return numHeads;
    }

    @Override
    public int getFeedForwardDim() {
        return feedForwardDim;
    }

    @Override
    public OptionalDouble getLearningRate() {
        return learningRate;
    }

    @Override
    public OptionalInt getTrainSteps() {
        return trainSteps;
    }

    @Override
    public OptionalDouble getFinalLoss() {
        return finalLoss;
    }

    @Override
    public Optional<String> getCorpusName() {
        return corpusName;
    }
}