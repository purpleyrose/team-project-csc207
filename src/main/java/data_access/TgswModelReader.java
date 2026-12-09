package data_access;

import static data_access.TgswModelWeightsDataAccessObject.KEY_ARCHITECTURE;
import static data_access.TgswModelWeightsDataAccessObject.KEY_CONTEXT_LENGTH;
import static data_access.TgswModelWeightsDataAccessObject.KEY_CORPUS_NAME;
import static data_access.TgswModelWeightsDataAccessObject.KEY_D_FF;
import static data_access.TgswModelWeightsDataAccessObject.KEY_D_MODEL;
import static data_access.TgswModelWeightsDataAccessObject.KEY_FINAL_LOSS;
import static data_access.TgswModelWeightsDataAccessObject.KEY_LEARNING_RATE;
import static data_access.TgswModelWeightsDataAccessObject.KEY_N_HEADS;
import static data_access.TgswModelWeightsDataAccessObject.KEY_N_LAYERS;
import static data_access.TgswModelWeightsDataAccessObject.KEY_TRAIN_STEPS;
import static data_access.TgswModelWeightsDataAccessObject.KEY_VOCAB_SIZE;
import static data_access.TgswModelWeightsDataAccessObject.MAGIC;
import static data_access.TgswModelWeightsDataAccessObject.TAG_F32;
import static data_access.TgswModelWeightsDataAccessObject.TAG_I32;
import static data_access.TgswModelWeightsDataAccessObject.TAG_STR;
import static data_access.TgswModelWeightsDataAccessObject.TOKENIZER_BPE;
import static data_access.TgswModelWeightsDataAccessObject.TOKENIZER_CHAR;
import static data_access.TgswModelWeightsDataAccessObject.VERSION;

import entities.Model;
import entities.ModelConfig;
import entities.ModelFactory;
import entities.Tokenizer;
import entities.TokenizerFactory;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.zip.CRC32;
import torch.Tensor;
import torch.TensorFactory;
import use_case.save_load_model.InvalidWeightFileException;

/**
 * Reads models from the version 1 {@code .tgsw} format described in
 * {@code docs/weight-format.md}.
 *
 * <p>Reading happens in three stages, so each kind of problem is reported
 * clearly:</p>
 * <ol>
 *   <li>Parse the byte layout, rejecting truncated or structurally invalid files.</li>
 *   <li>Verify the checksum, so the next stage only ever sees uncorrupted data.</li>
 *   <li>Check the contents and rebuild the model with the factories. Whether an
 *       architecture, tokenizer, or set of weights is valid is decided by the
 *       factories and {@link Model#loadParameters}, not by this class.</li>
 * </ol>
 */
final class TgswModelReader {

    /** The seed passed to the model factory; irrelevant because every weight is replaced. */
    private static final long SEED = 0L;
    /** Size of the CRC32 footer in bytes. */
    private static final int FOOTER_BYTES = 4;

    private final ModelFactory modelFactory;
    private final TokenizerFactory tokenizerFactory;
    private final TensorFactory tensorFactory;

    TgswModelReader(ModelFactory modelFactory, TokenizerFactory tokenizerFactory,
                    TensorFactory tensorFactory) {
        this.modelFactory = modelFactory;
        this.tokenizerFactory = tokenizerFactory;
        this.tensorFactory = tensorFactory;
    }

    /**
     * Rebuilds a model from the complete contents of a {@code .tgsw} file.
     *
     * @param bytes every byte of the file
     * @return the loaded model
     * @throws InvalidWeightFileException if the contents are not a valid model
     */
    Model read(byte[] bytes) throws InvalidWeightFileException {
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes));
        Map<String, Object> config;
        String tokenizerType;
        List<String> tokens;
        List<int[]> merges;
        Map<String, Tensor> tensors;
        try {
            readHeader(in);
            config = readConfig(in);
            tokenizerType = readString(in);
            if (!TOKENIZER_CHAR.equals(tokenizerType) && !TOKENIZER_BPE.equals(tokenizerType)) {
                throw new InvalidWeightFileException(
                        "Unknown tokenizer type '" + tokenizerType + "'");
            }
            tokens = readTokens(in);
            merges = TOKENIZER_BPE.equals(tokenizerType) ? readMerges(in) : List.of();
            tensors = readTensors(in);
            verifyFooter(in, bytes);
        } catch (EOFException e) {
            throw new InvalidWeightFileException("File is truncated");
        } catch (IOException e) {
            // A byte array never fails to read except at its end.
            throw new IllegalStateException(e);
        }

        ModelConfig modelConfig = new LoadedConfig(config);
        if (tokens.size() != modelConfig.getVocabSize()) {
            throw new InvalidWeightFileException("Tokenizer has " + tokens.size()
                    + " tokens but vocab_size is " + modelConfig.getVocabSize());
        }
        try {
            Tokenizer tokenizer = tokenizerFactory.create(tokenizerType, tokens, merges);
            Model model = modelFactory.create(modelConfig, tokenizer, SEED);
            model.loadParameters(tensors);
            return model;
        } catch (IllegalArgumentException e) {
            throw new InvalidWeightFileException(e.getMessage());
        }
    }

    // ------------------------------------------------------------------
    // Sections
    // ------------------------------------------------------------------

    private static void readHeader(DataInputStream in)
            throws IOException, InvalidWeightFileException {
        byte[] magic = new byte[MAGIC.length];
        in.readFully(magic);
        if (!Arrays.equals(MAGIC, magic)) {
            throw new InvalidWeightFileException("Not a .tgsw file");
        }
        int version = in.readInt();
        if (version != VERSION) {
            throw new InvalidWeightFileException("Unsupported .tgsw version " + version
                    + " (max supported: " + VERSION + ")");
        }
        in.readInt(); // flags: readers must ignore unknown bits
    }

    /**
     * Reads the config into a map whose values are {@code Integer}, {@code Float} or
     * {@code String}.
     */
    private static Map<String, Object> readConfig(DataInputStream in)
            throws IOException, InvalidWeightFileException {
        int count = in.readInt();
        Map<String, Object> config = new HashMap<>();
        for (int i = 0; i < count; i++) {
            String key = readString(in);
            int tag = in.readUnsignedByte();
            Object value;
            switch (tag) {
                case TAG_I32:
                    value = in.readInt();
                    break;
                case TAG_F32:
                    value = in.readFloat();
                    break;
                case TAG_STR:
                    value = readString(in);
                    break;
                default:
                    throw new InvalidWeightFileException("Unknown config type tag " + tag
                            + " for key '" + key + "'");
            }
            if (config.put(key, value) != null) {
                throw new InvalidWeightFileException("Duplicate config key '" + key + "'");
            }
        }
        return config;
    }

    private static List<String> readTokens(DataInputStream in)
            throws IOException, InvalidWeightFileException {
        int count = in.readInt();
        List<String> tokens = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            tokens.add(readString(in));
        }
        return tokens;
    }

    private static List<int[]> readMerges(DataInputStream in) throws IOException {
        int count = in.readInt();
        List<int[]> merges = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            merges.add(new int[] {in.readInt(), in.readInt()});
        }
        return merges;
    }

    private Map<String, Tensor> readTensors(DataInputStream in)
            throws IOException, InvalidWeightFileException {
        int count = in.readInt();
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        for (int i = 0; i < count; i++) {
            String name = readString(in);
            if (tensors.containsKey(name)) {
                throw new InvalidWeightFileException("Duplicate tensor '" + name + "'");
            }
            int rank = in.readInt();
            if (rank < 1) {
                throw new InvalidWeightFileException(
                        "Tensor '" + name + "' has invalid rank " + rank);
            }
            requireAvailable(in, (long) rank * Integer.BYTES);
            int[] shape = new int[rank];
            long elements = 1;
            for (int d = 0; d < rank; d++) {
                shape[d] = in.readInt();
            }
            for (int dim : shape) {
                if (dim < 1) {
                    throw new InvalidWeightFileException("Tensor '" + name + "' has invalid shape "
                            + Arrays.toString(shape));
                }
                elements *= dim;
                // Checked inside the loop so the product cannot overflow.
                requireAvailable(in, elements * Float.BYTES);
            }
            float[] data = new float[(int) elements];
            for (int j = 0; j < data.length; j++) {
                data[j] = in.readFloat();
            }
            tensors.put(name, tensorFactory.create(data, shape));
        }
        return tensors;
    }

    private static void verifyFooter(DataInputStream in, byte[] bytes)
            throws IOException, InvalidWeightFileException {
        if (in.available() > FOOTER_BYTES) {
            throw new InvalidWeightFileException("Unexpected data after footer");
        }
        int checkedLength = bytes.length - in.available();
        int stored = in.readInt();
        CRC32 crc = new CRC32();
        crc.update(bytes, 0, checkedLength);
        if ((int) crc.getValue() != stored) {
            throw new InvalidWeightFileException("Checksum mismatch: file is corrupted");
        }
    }

    // ------------------------------------------------------------------
    // Primitives
    // ------------------------------------------------------------------

    /**
     * Reads a length-prefixed UTF-8 string, the counterpart of the writer's
     * {@code writeString}.
     */
    private static String readString(DataInputStream in)
            throws IOException, InvalidWeightFileException {
        int length = in.readInt();
        if (length < 0) {
            throw new InvalidWeightFileException("Invalid string length " + length);
        }
        requireAvailable(in, length);
        byte[] bytes = new byte[length];
        in.readFully(bytes);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    /**
     * Rejects a length field larger than the rest of the file before anything
     * is allocated, so a corrupted length cannot cause an {@code OutOfMemoryError}.
     */
    private static void requireAvailable(DataInputStream in, long bytesNeeded)
            throws IOException, InvalidWeightFileException {
        if (bytesNeeded > in.available()) {
            throw new InvalidWeightFileException("File is truncated");
        }
    }

    // ------------------------------------------------------------------
    // Config
    // ------------------------------------------------------------------

    /** The configuration read from a file. Optional keys with the wrong type are ignored. */
    private static final class LoadedConfig implements ModelConfig {
        private final String architecture;
        private final int vocabSize;
        private final int contextLength;
        private final int modelDim;
        private final int numLayers;
        private final int numHeads;
        private final int feedForwardDim;
        private final OptionalDouble learningRate;
        private final OptionalInt trainSteps;
        private final OptionalDouble finalLoss;
        private final Optional<String> corpusName;

        LoadedConfig(Map<String, Object> config) throws InvalidWeightFileException {
            architecture = (String) required(config, KEY_ARCHITECTURE, String.class);
            vocabSize = requiredInt(config, KEY_VOCAB_SIZE);
            contextLength = requiredInt(config, KEY_CONTEXT_LENGTH);
            modelDim = requiredInt(config, KEY_D_MODEL);
            numLayers = requiredInt(config, KEY_N_LAYERS);
            numHeads = requiredInt(config, KEY_N_HEADS);
            feedForwardDim = requiredInt(config, KEY_D_FF);
            Object lr = config.get(KEY_LEARNING_RATE);
            learningRate = lr instanceof Float
                    ? OptionalDouble.of((Float) lr)
                    : OptionalDouble.empty();
            Object steps = config.get(KEY_TRAIN_STEPS);
            trainSteps = steps instanceof Integer
                    ? OptionalInt.of((Integer) steps)
                    : OptionalInt.empty();
            Object loss = config.get(KEY_FINAL_LOSS);
            finalLoss = loss instanceof Float
                    ? OptionalDouble.of((Float) loss)
                    : OptionalDouble.empty();
            Object corpus = config.get(KEY_CORPUS_NAME);
            corpusName = corpus instanceof String ? Optional.of((String) corpus) : Optional.empty();
        }

        private static Object required(Map<String, Object> config, String key, Class<?> type)
                throws InvalidWeightFileException {
            Object value = config.get(key);
            if (value == null) {
                throw new InvalidWeightFileException("Missing required config key '" + key + "'");
            }
            if (!type.isInstance(value)) {
                throw new InvalidWeightFileException("Config key '" + key + "' has the wrong type");
            }
            return value;
        }

        private static int requiredInt(Map<String, Object> config, String key)
                throws InvalidWeightFileException {
            int value = (Integer) required(config, key, Integer.class);
            if (value < 0) {
                throw new InvalidWeightFileException("Config value '" + key
                        + "' must not be negative, got " + value);
            }
            return value;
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
}
