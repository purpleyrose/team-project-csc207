package model;

import entities.Model;
import entities.ModelConfig;
import entities.Tokenizer;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * The simplest language model: it predicts the next token from the current one only.
 *
 * <p>Its only weight is a {@code [vocab, vocab]} table whose row {@code t} holds the
 * scores (logits) for which token comes after token {@code t}.</p>
 */
public final class BigramModel implements TrainableModel {

    /** Name of the score table, as saved in .tgsw files. */
    public static final String TABLE = "embed.token";

    /** Creates tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();
    /** Standard deviation of the random starting weights. */
    private static final double INIT_STD = 0.02;

    /** The model's settings. */
    private final ModelConfig config;
    /** Converts between text and token IDs. */
    private final Tokenizer tokenizer;
    /** The [vocab, vocab] table of next-token scores. */
    private final Parameter table;

    /**
     * Creates a bigram model with small random weights.
     *
     * @param config    settings; the architecture must be "bigram"
     * @param tokenizer the tokenizer; its vocabulary size must match the config's
     * @param seed      seed for the starting weights
     * @throws IllegalArgumentException if the architecture or vocabulary size does not match
     */
    public BigramModel(ModelConfig config, Tokenizer tokenizer, long seed) {
        if (!"bigram".equals(config.getArchitecture())) {
            throw new IllegalArgumentException("BigramModel needs architecture 'bigram', got '"
                    + config.getArchitecture() + "'");
        }
        if (tokenizer.tokens().size() != config.getVocabSize()) {
            throw new IllegalArgumentException("Tokenizer has " + tokenizer.tokens().size()
                    + " tokens but vocab_size is " + config.getVocabSize());
        }
        this.config = config;
        this.tokenizer = tokenizer;
        int vocab = config.getVocabSize();
        Random random = new Random(seed);
        float[] weights = new float[vocab * vocab];
        for (int i = 0; i < weights.length; i++) {
            weights[i] = (float) (random.nextGaussian() * INIT_STD);
        }
        this.table = new Parameter(FACTORY.create(weights, new int[]{vocab, vocab}));
    }

    /**
     * Computes the next-token scores for each input token.
     *
     * @param tokens the input token IDs
     * @return a {@code [tokens.length, vocab]} variable of scores, ready for cross-entropy
     */
    @Override
    public Variable forward(int[] tokens) {
        return Variable.embedding(table.get(), tokens);
    }

    /**
     * Returns the scores for the token that follows {@code token}, for generating text.
     *
     * @param token the current token ID
     * @return {@code vocab} scores
     */
    public float[] nextTokenScores(int token) {
        return table.value().slice(0, token, token + 1).toArray();
    }

    /**
     * Returns the trainable weights, for an optimizer.
     *
     * @return the parameters
     */
    @Override
    public List<Parameter> trainableParameters() {
        return List.of(table);
    }

    @Override
    public LinkedHashMap<String, Tensor> parameters() {
        LinkedHashMap<String, Tensor> map = new LinkedHashMap<>();
        map.put(TABLE, table.value());
        return map;
    }

    @Override
    public ModelConfig config() {
        return config;
    }

    @Override
    public Tokenizer tokenizer() {
        return tokenizer;
    }

    @Override
    public void loadParameters(Map<String, Tensor> parameters) {
        Map<String, Tensor> expected = parameters();
        for (String name : expected.keySet()) {
            if (!parameters.containsKey(name)) {
                throw new IllegalArgumentException("Missing tensor '" + name + "'");
            }
        }
        for (String name : parameters.keySet()) {
            if (!expected.containsKey(name)) {
                throw new IllegalArgumentException("Unexpected tensor '" + name + "'");
            }
        }
        Tensor loaded = parameters.get(TABLE);
        int[] want = expected.get(TABLE).shape();
        if (!Arrays.equals(loaded.shape(), want)) {
            throw new IllegalArgumentException("Shape mismatch for '" + TABLE + "': file "
                    + Arrays.toString(loaded.shape()) + ", model " + Arrays.toString(want));
        }
        table.set(loaded);
    }


}
