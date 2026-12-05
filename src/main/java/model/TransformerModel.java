package model;

import entities.ModelConfig;
import entities.Tokenizer;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;


/**
 * A small GPT-style transformer: token and position embeddings, a stack of
 * {@link TransformerBlock}s, a final layer norm, and a layer that scores every
 * possible next token.
 */
public final class TransformerModel implements TrainableModel {
    /** Creates tensors. */
    private static final TensorFactory FACTORY = new FastTensorFactory();
    /** Standard deviation of the random starting embeddings. */
    private static final double INIT_STD = 0.02;
    /** Small number layer norm adds before dividing, so it never divides by zero. */
    private static final float EPSILON = 1e-5f;

    /** The model's settings. */
    private final ModelConfig config;
    /** Converts between text and token IDs. */
    private final Tokenizer tokenizer;

    /** One row per token ID, shape {@code [vocabSize, dModel]}. */
    private final Parameter tokenEmbedding;
    /** One row per position in the context, shape {@code [contextLength, dModel]}. */
    private final Parameter positionEmbedding;
    /** The transformer blocks, applied in order. */
    private final List<TransformerBlock> blocks;
    /** Final layer norm scale, shape {@code [dModel]}, starts as all 1s. */
    private final Parameter lnFinalGamma;
    /** Final layer norm shift, shape {@code [dModel]}, starts as all 0s. */
    private final Parameter lnFinalBeta;
    /** Turns each row into one score per token ID: {@code dModel → vocabSize}, no bias. */
    private final Linear lmHead;

    /** Every parameter by its spec name, in the spec's order. */
    private final LinkedHashMap<String, Parameter> named;

    /**
     * Creates a transformer with small random weights.
     *
     * @param config    settings; the architecture must be "transformer"
     * @param tokenizer the tokenizer; its vocabulary size must match the config's
     * @param seed      seed for the starting weights
     * @throws IllegalArgumentException if the architecture or vocabulary size does not match,
     *                                  or the number of heads does not divide d_model
     */
    public TransformerModel(ModelConfig config, Tokenizer tokenizer, long seed) {
        if (!"transformer".equals(config.getArchitecture())) {
            throw new IllegalArgumentException("TransformerModel needs architecture 'transformer', got '"
                    + config.getArchitecture() + "'");
        }
        if (tokenizer.tokens().size() != config.getVocabSize()) {
            throw new IllegalArgumentException("Tokenizer has " + tokenizer.tokens().size()
                    + " tokens but vocab_size is " + config.getVocabSize());
        }
        this.config = config;
        this.tokenizer = tokenizer;
        int vocab = config.getVocabSize();
        int dModel = config.getDModel();
        int contextLength = config.getContextLength();
        int nLayers = config.getNLayers();
        int nHeads = config.getNHeads();
        int dFf = config.getDFf();
        Random random = new Random(seed);
        this.tokenEmbedding = randomParameter(vocab, dModel, random);
        this.positionEmbedding = randomParameter(contextLength, dModel, random);
        List<TransformerBlock> blockList = new ArrayList<>();
        for (int i = 0; i < nLayers; i++) {
            blockList.add(new TransformerBlock("blocks." + i, dModel, nHeads, dFf, random));
        }
        this.blocks = List.copyOf(blockList);
        this.lnFinalGamma = new Parameter(FACTORY.ones(dModel));
        this.lnFinalBeta = new Parameter(FACTORY.zeros(dModel));
        this.lmHead = new Linear("lm_head", dModel, vocab, false, random);
        this.named = buildNamed();
    }

    /**
     * Collects every parameter under its spec name, in the spec's order.
     *
     * @return the parameters by name
     */
    private LinkedHashMap<String, Parameter> buildNamed() {
        LinkedHashMap<String, Parameter> map = new LinkedHashMap<>();
        map.put("embed.token", tokenEmbedding);
        map.put("embed.position", positionEmbedding);
        for (TransformerBlock block : blocks) {
            map.putAll(block.namedParameters());
        }
        map.put("ln_final.gamma", lnFinalGamma);
        map.put("ln_final.beta", lnFinalBeta);
        map.putAll(lmHead.namedParameters());
        return map;
    }

    /**
     * Creates a parameter of small random numbers.
     *
     * @param rows   number of rows
     * @param cols   number of columns
     * @param random the model's shared random
     * @return the parameter, shape {@code [rows, cols]}
     */
    private static Parameter randomParameter(int rows, int cols, Random random) {
        float[] data = new float[rows * cols];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (random.nextGaussian() * INIT_STD);
        }
        return new Parameter(FACTORY.create(data, new int[]{rows, cols}));
    }

    /**
     * Runs the model on one sequence of token IDs.
     *
     * @param tokens the input token IDs; between 1 and the context length of them
     * @return the logits, shape {@code [tokens.length, vocabSize]}; row {@code i} scores
     *         every token that could come after {@code tokens[i]}
     * @throws IllegalArgumentException if there are no tokens or more than the context length
     */
    @Override
    public Variable forward(int[] tokens) {
        int seqLen = tokens.length;
        if (seqLen < 1 || seqLen > config.getContextLength()) {
            throw new IllegalArgumentException("Got " + seqLen
                    + " tokens but the context length is " + config.getContextLength());
        }

        // Position IDs 0, 1, 2, ..., seqLen - 1.
        int[] positions = new int[seqLen];
        for (int i = 0; i < seqLen; i++) {
            positions[i] = i;
        }

        // [seqLen, dModel]: each token's row plus its position's row.
        Variable x = Variable.embedding(tokenEmbedding.get(), tokens)
                .add(Variable.embedding(positionEmbedding.get(), positions));

        for (TransformerBlock block : blocks) {
            // [seqLen, dModel]
            x = block.forward(x);
        }

        // [seqLen, dModel]
        x = x.layerNorm(lnFinalGamma.get(), lnFinalBeta.get(), EPSILON);
        // [seqLen, vocabSize]
        return lmHead.forward(x);
    }

    /**
     * Returns every learnable weight, for the optimizer, in the spec's order.
     *
     * @return the parameters
     */
    @Override
    public List<Parameter> trainableParameters() {
        return List.copyOf(named.values());
    }

    @Override
    public LinkedHashMap<String, Tensor> parameters() {
        LinkedHashMap<String, Tensor> map = new LinkedHashMap<>();
        for (Map.Entry<String, Parameter> entry : named.entrySet()) {
            map.put(entry.getKey(), entry.getValue().value());
        }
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

    /**
     * Replaces every weight with the loaded tensors.
     *
     * @param parameters tensors by spec name
     * @throws IllegalArgumentException if a tensor is missing, unexpected, or the wrong shape;
     *                                  the model is unchanged when this is thrown
     */
    @Override
    public void loadParameters(Map<String, Tensor> parameters) {
        for (String name : named.keySet()) {
            if (!parameters.containsKey(name)) {
                throw new IllegalArgumentException("Missing tensor '" + name + "'");
            }
        }
        for (String name : parameters.keySet()) {
            if (!named.containsKey(name)) {
                throw new IllegalArgumentException("Unexpected tensor '" + name + "'");
            }
        }
        for (Map.Entry<String, Parameter> entry : named.entrySet()) {
            int[] expected = entry.getValue().value().shape();
            int[] actual = parameters.get(entry.getKey()).shape();
            if (!Arrays.equals(actual, expected)) {
                throw new IllegalArgumentException("Shape mismatch for '" + entry.getKey()
                        + "': file " + Arrays.toString(actual)
                        + ", model " + Arrays.toString(expected));
            }
        }
        for (Map.Entry<String, Parameter> entry : named.entrySet()) {
            entry.getValue().set(parameters.get(entry.getKey()));
        }
    }
}
