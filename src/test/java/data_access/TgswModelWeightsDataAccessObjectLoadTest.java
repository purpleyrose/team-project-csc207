package data_access;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import entities.Model;
import entities.ModelConfig;
import entities.Tokenizer;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.zip.CRC32;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import torch.NaiveTensorFactory;
import torch.Tensor;
import torch.TensorFactory;
import use_case.save_load_model.InvalidWeightFileException;

/**
 * Tests for {@link TgswModelWeightsDataAccessObject#load}. Input files are built
 * with a small writer written from {@code docs/weight-format.md}, independent
 * of the class under test, so each rule can be broken on its own with a valid
 * checksum.
 */
class TgswModelWeightsDataAccessObjectLoadTest {

    private static final TensorFactory TENSORS = new NaiveTensorFactory();

    /** The parameter names and shapes every model from the stub factory expects. */
    private static final Map<String, int[]> EXPECTED_SHAPES = new LinkedHashMap<>();

    static {
        EXPECTED_SHAPES.put("embed.token", new int[] {4, 2});
        EXPECTED_SHAPES.put("lm_head.weight", new int[] {2, 4});
    }

    @TempDir
    Path dir;

    private final TgswModelWeightsDataAccessObject dao = new TgswModelWeightsDataAccessObject(
            (config, tokenizer, seed) -> {
                if (!"transformer".equals(config.getArchitecture())) {
                    throw new IllegalArgumentException(
                            "Unknown architecture '" + config.getArchitecture() + "'");
                }
                return new FakeModel(config, tokenizer);
            },
            FakeTokenizer::new,
            TENSORS);

    // ------------------------------------------------------------------
    // Successful loads
    // ------------------------------------------------------------------

    @Test
    void loadsConfigTokenizerAndWeights() throws Exception {
        Model model = load(TgswFile.valid().build());

        ModelConfig config = model.config();
        assertEquals("transformer", config.getArchitecture());
        assertEquals(4, config.getVocabSize());
        assertEquals(8, config.getContextLength());
        assertEquals(2, config.getModelDim());
        assertEquals(1, config.getNumLayers());
        assertEquals(1, config.getNumHeads());
        assertEquals(8, config.getFeedForwardDim());
        assertEquals(OptionalDouble.of(0.001f), config.getLearningRate());
        assertEquals(OptionalInt.of(500), config.getTrainSteps());
        assertEquals(OptionalDouble.of(1.25f), config.getFinalLoss());
        assertEquals(Optional.of("Shakespeare sonnets"), config.getCorpusName());

        assertEquals("char", model.tokenizer().type());
        assertEquals(List.of("a", "b", " ", "\n"), model.tokenizer().tokens());
        assertEquals(List.of(), model.tokenizer().merges());

        Tensor embed = model.parameters().get("embed.token");
        assertArrayEquals(new int[] {4, 2}, embed.shape());
        assertArrayEquals(new float[] {0, 1, 2, 3, 4, 5, 6, 7}, embed.toArray());
        Tensor head = model.parameters().get("lm_head.weight");
        assertArrayEquals(new int[] {2, 4}, head.shape());
        assertArrayEquals(new float[] {8, 9, 10, 11, 12, 13, 14, 15}, head.toArray());
    }

    @Test
    void savingLoadedModelReproducesTheFile() throws Exception {
        byte[] original = TgswFile.valid().build();
        Model model = load(original);

        Path saved = dir.resolve("resaved.tgsw");
        dao.save(saved.toString(), model);

        assertArrayEquals(original, Files.readAllBytes(saved));
    }

    @Test
    void loadsBpeTokenizerWithMerges() throws Exception {
        TgswFile file = TgswFile.valid();
        file.tokenizerType = "bpe";
        file.merges = List.of(new int[] {0, 1}, new int[] {2, 3});

        Tokenizer tokenizer = load(file.build()).tokenizer();
        assertEquals("bpe", tokenizer.type());
        assertEquals(2, tokenizer.merges().size());
        assertArrayEquals(new int[] {0, 1}, tokenizer.merges().get(0));
        assertArrayEquals(new int[] {2, 3}, tokenizer.merges().get(1));
    }

    @Test
    void optionalConfigKeysCanBeAbsent() throws Exception {
        TgswFile file = TgswFile.valid()
                .remove("learning_rate").remove("train_steps").remove("final_loss")
                .remove("corpus_name");

        ModelConfig config = load(file.build()).config();
        assertEquals(OptionalDouble.empty(), config.getLearningRate());
        assertEquals(OptionalInt.empty(), config.getTrainSteps());
        assertEquals(OptionalDouble.empty(), config.getFinalLoss());
        assertEquals(Optional.empty(), config.getCorpusName());
    }

    @Test
    void ignoresUnknownConfigKeys() throws Exception {
        TgswFile file = TgswFile.valid().put("dropout", 1, 0.1f);
        assertEquals(4, load(file.build()).config().getVocabSize());
    }

    @Test
    void ignoresHeaderFlags() throws Exception {
        TgswFile file = TgswFile.valid();
        file.flags = 0xFF;
        assertEquals(4, load(file.build()).config().getVocabSize());
    }

    @Test
    void matchesTensorsByNameNotPosition() throws Exception {
        TgswFile file = TgswFile.valid();
        Collections.reverse(file.tensors);

        Model model = load(file.build());
        assertArrayEquals(new float[] {0, 1, 2, 3, 4, 5, 6, 7},
                model.parameters().get("embed.token").toArray());
    }

    // ------------------------------------------------------------------
    // Header (rules 1, 2)
    // ------------------------------------------------------------------

    @Test
    void rejectsWrongMagic() throws IOException {
        TgswFile file = TgswFile.valid();
        file.magic = "PK\3\4".getBytes(StandardCharsets.ISO_8859_1);
        assertInvalid(file.build(), "Not a .tgsw file");
    }

    @Test
    void rejectsNewerVersion() throws IOException {
        TgswFile file = TgswFile.valid();
        file.version = 2;
        assertInvalid(file.build(), "Unsupported .tgsw version 2 (max supported: 1)");
    }

    // ------------------------------------------------------------------
    // Config (rule 3)
    // ------------------------------------------------------------------

    @Test
    void rejectsMissingRequiredKey() throws IOException {
        assertInvalid(TgswFile.valid().remove("d_model").build(),
                "Missing required config key 'd_model'");
    }

    @Test
    void rejectsRequiredKeyWithWrongType() throws IOException {
        TgswFile file = TgswFile.valid().remove("d_model").put("d_model", 1, 2f);
        assertInvalid(file.build(), "Config key 'd_model' has the wrong type");
    }

    @Test
    void rejectsMissingArchitecture() throws IOException {
        assertInvalid(TgswFile.valid().remove("architecture").build(),
                "Missing required config key 'architecture'");
    }

    @Test
    void rejectsNegativeRequiredValue() throws IOException {
        TgswFile file = TgswFile.valid().remove("d_model").put("d_model", 0, -1);
        assertInvalid(file.build(), "Config value 'd_model' must not be negative, got -1");
    }

    @Test
    void rejectsUnknownConfigTypeTag() throws IOException {
        assertInvalid(TgswFile.valid().put("future", 7, 0).build(),
                "Unknown config type tag 7 for key 'future'");
    }

    @Test
    void rejectsDuplicateConfigKey() throws IOException {
        assertInvalid(TgswFile.valid().put("d_model", 0, 2).build(),
                "Duplicate config key 'd_model'");
    }

    // ------------------------------------------------------------------
    // Tokenizer (rules 4, 5)
    // ------------------------------------------------------------------

    @Test
    void rejectsTokenizerVocabMismatch() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tokens = List.of("a", "b", "c");
        assertInvalid(file.build(), "Tokenizer has 3 tokens but vocab_size is 4");
    }

    @Test
    void rejectsUnknownTokenizerType() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tokenizerType = "word";
        assertInvalid(file.build(), "Unknown tokenizer type 'word'");
    }

    @Test
    void reportsTokenizerFactoryRejectionAsInvalidFile() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tokenizerType = "bpe";
        file.merges = List.of(new int[] {0, 99});
        assertInvalid(file.build(), "Merge 0 refers to unknown token ID 99");
    }

    // ------------------------------------------------------------------
    // Tensors (rules 6, 7, 8, 9)
    // ------------------------------------------------------------------

    @Test
    void rejectsTensorWithZeroDimension() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.set(0, new FileTensor("embed.token", new int[] {0, 2}, new float[0]));
        assertInvalid(file.build(), "Tensor 'embed.token' has invalid shape [0, 2]");
    }

    @Test
    void rejectsRankZeroTensor() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.set(0, new FileTensor("embed.token", new int[0], new float[0]));
        assertInvalid(file.build(), "Tensor 'embed.token' has invalid rank 0");
    }

    @Test
    void rejectsDuplicateTensor() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.add(file.tensors.get(1));
        assertInvalid(file.build(), "Duplicate tensor 'lm_head.weight'");
    }

    @Test
    void rejectsMissingTensor() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.remove(1);
        assertInvalid(file.build(), "Missing tensor 'lm_head.weight'");
    }

    @Test
    void rejectsUnexpectedTensor() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.add(new FileTensor("foo", new int[] {1}, new float[] {0}));
        assertInvalid(file.build(), "Unexpected tensor 'foo'");
    }

    @Test
    void rejectsWrongShapedTensor() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.set(0, new FileTensor("embed.token", new int[] {2, 4}, new float[8]));
        assertInvalid(file.build(), "Shape mismatch for 'embed.token': file [2, 4], model [4, 2]");
    }

    @Test
    void rejectsUnknownArchitecture() throws IOException {
        TgswFile file = TgswFile.valid().remove("architecture").put("architecture", 2, "lstm");
        assertInvalid(file.build(), "Unknown architecture 'lstm'");
    }

    // ------------------------------------------------------------------
    // Structure and checksum (rules 10, 11, 12)
    // ------------------------------------------------------------------

    @Test
    void rejectsFileCutInHalf() throws IOException {
        byte[] bytes = TgswFile.valid().build();
        assertInvalid(Arrays.copyOf(bytes, bytes.length / 2), "File is truncated");
    }

    @Test
    void rejectsFileMissingPartOfFooter() throws IOException {
        byte[] bytes = TgswFile.valid().build();
        assertInvalid(Arrays.copyOf(bytes, bytes.length - 2), "File is truncated");
    }

    @Test
    void rejectsEmptyFile() throws IOException {
        assertInvalid(new byte[0], "File is truncated");
    }

    @Test
    void rejectsDataAfterFooter() throws IOException {
        byte[] bytes = TgswFile.valid().build();
        assertInvalid(Arrays.copyOf(bytes, bytes.length + 1), "Unexpected data after footer");
    }

    @Test
    void rejectsFlippedByte() throws IOException {
        byte[] bytes = TgswFile.valid().build();
        bytes[bytes.length - 5] ^= 0x01;   // last byte of the last float
        assertInvalid(bytes, "Checksum mismatch: file is corrupted");
    }

    @Test
    void rejectsHugeStringLengthWithoutAllocating() throws IOException {
        byte[] bytes = TgswFile.valid().build();
        // The first config key's length follows the 12-byte header and the entry count.
        bytes[16] = 0x7F;
        assertInvalid(bytes, "File is truncated");
    }

    @Test
    void rejectsHugeTensorWithoutAllocating() throws IOException {
        TgswFile file = TgswFile.valid();
        file.tensors.set(0,
                new FileTensor("embed.token", new int[] {65536, 65536, 65536}, new float[0]));
        assertInvalid(file.build(), "File is truncated");
    }

    // ------------------------------------------------------------------
    // I/O failures
    // ------------------------------------------------------------------

    @Test
    void missingFileIsAnIoException() {
        assertThrows(IOException.class, () -> dao.load(dir.resolve("absent.tgsw").toString()));
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    private Model load(byte[] bytes) throws IOException, InvalidWeightFileException {
        Path file = dir.resolve("model.tgsw");
        Files.write(file, bytes);
        return dao.load(file.toString());
    }

    private void assertInvalid(byte[] bytes, String message) throws IOException {
        Path file = dir.resolve("model.tgsw");
        Files.write(file, bytes);
        InvalidWeightFileException e = assertThrows(InvalidWeightFileException.class,
                () -> dao.load(file.toString()));
        assertEquals(message, e.getMessage());
    }

    // ---- stubs ----

    /**
     * A model that checks loaded parameters against {@link #EXPECTED_SHAPES}, like a real one
     * would.
     */
    private static final class FakeModel implements Model {
        private final ModelConfig config;
        private final Tokenizer tokenizer;
        private final LinkedHashMap<String, Tensor> parameters = new LinkedHashMap<>();

        FakeModel(ModelConfig config, Tokenizer tokenizer) {
            this.config = config;
            this.tokenizer = tokenizer;
        }

        @Override
        public LinkedHashMap<String, Tensor> parameters() {
            return parameters;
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
        public void loadParameters(Map<String, Tensor> loaded) {
            for (Map.Entry<String, int[]> expected : EXPECTED_SHAPES.entrySet()) {
                Tensor tensor = loaded.get(expected.getKey());
                if (tensor == null) {
                    throw new IllegalArgumentException(
                            "Missing tensor '" + expected.getKey() + "'");
                }
                if (!Arrays.equals(expected.getValue(), tensor.shape())) {
                    throw new IllegalArgumentException("Shape mismatch for '" + expected.getKey()
                            + "': file " + Arrays.toString(tensor.shape()) + ", model "
                            + Arrays.toString(expected.getValue()));
                }
            }
            for (String name : loaded.keySet()) {
                if (!EXPECTED_SHAPES.containsKey(name)) {
                    throw new IllegalArgumentException("Unexpected tensor '" + name + "'");
                }
            }
            for (String name : EXPECTED_SHAPES.keySet()) {
                parameters.put(name, loaded.get(name));
            }
        }
    }

    /** A tokenizer that only holds its data, rejecting merges that refer to unknown tokens. */
    private static final class FakeTokenizer implements Tokenizer {
        private final String type;
        private final List<String> tokens;
        private final List<int[]> merges;

        FakeTokenizer(String type, List<String> tokens, List<int[]> merges) {
            for (int i = 0; i < merges.size(); i++) {
                for (int id : merges.get(i)) {
                    if (id < 0 || id >= tokens.size()) {
                        throw new IllegalArgumentException(
                                "Merge " + i + " refers to unknown token ID " + id);
                    }
                }
            }
            this.type = type;
            this.tokens = tokens;
            this.merges = merges;
        }

        @Override
        public String type() {
            return type;
        }

        @Override
        public List<String> tokens() {
            return tokens;
        }

        @Override
        public List<int[]> merges() {
            return merges;
        }
    }

    // ---- independent writer, written from docs/weight-format.md ----

    private static final class ConfigEntry {
        final String key;
        final int tag;
        final Object value;

        ConfigEntry(String key, int tag, Object value) {
            this.key = key;
            this.tag = tag;
            this.value = value;
        }
    }

    private static final class FileTensor {
        final String name;
        final int[] shape;
        final float[] data;

        FileTensor(String name, int[] shape, float[] data) {
            this.name = name;
            this.shape = shape;
            this.data = data;
        }
    }

    /**
     * The contents of a {@code .tgsw} file, editable field by field. {@link #build}
     * always appends a correct checksum.
     */
    private static final class TgswFile {
        byte[] magic = "TGSW".getBytes(StandardCharsets.US_ASCII);
        int version = 1;
        int flags = 0;
        final List<ConfigEntry> config = new ArrayList<>();
        String tokenizerType = "char";
        List<String> tokens = List.of("a", "b", " ", "\n");
        List<int[]> merges = List.of();
        final List<FileTensor> tensors = new ArrayList<>();

        /** A valid file, with config keys in the order the DAO writes them. */
        static TgswFile valid() {
            TgswFile file = new TgswFile()
                    .put("architecture", 2, "transformer")
                    .put("vocab_size", 0, 4)
                    .put("context_length", 0, 8)
                    .put("d_model", 0, 2)
                    .put("n_layers", 0, 1)
                    .put("n_heads", 0, 1)
                    .put("d_ff", 0, 8)
                    .put("learning_rate", 1, 0.001f)
                    .put("train_steps", 0, 500)
                    .put("final_loss", 1, 1.25f)
                    .put("corpus_name", 2, "Shakespeare sonnets");
            file.tensors.add(new FileTensor("embed.token", new int[] {4, 2},
                    new float[] {0, 1, 2, 3, 4, 5, 6, 7}));
            file.tensors.add(new FileTensor("lm_head.weight", new int[] {2, 4},
                    new float[] {8, 9, 10, 11, 12, 13, 14, 15}));
            return file;
        }

        TgswFile put(String key, int tag, Object value) {
            config.add(new ConfigEntry(key, tag, value));
            return this;
        }

        TgswFile remove(String key) {
            config.removeIf(entry -> entry.key.equals(key));
            return this;
        }

        byte[] build() throws IOException {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            DataOutputStream out = new DataOutputStream(bytes);
            out.write(magic);
            out.writeInt(version);
            out.writeInt(flags);

            out.writeInt(config.size());
            for (ConfigEntry entry : config) {
                writeString(out, entry.key);
                out.writeByte(entry.tag);
                if (entry.value instanceof Integer) {
                    out.writeInt((Integer) entry.value);
                } else if (entry.value instanceof Float) {
                    out.writeFloat((Float) entry.value);
                } else {
                    writeString(out, (String) entry.value);
                }
            }

            writeString(out, tokenizerType);
            out.writeInt(tokens.size());
            for (String token : tokens) {
                writeString(out, token);
            }
            if ("bpe".equals(tokenizerType)) {
                out.writeInt(merges.size());
                for (int[] merge : merges) {
                    out.writeInt(merge[0]);
                    out.writeInt(merge[1]);
                }
            }

            out.writeInt(tensors.size());
            for (FileTensor tensor : tensors) {
                writeString(out, tensor.name);
                out.writeInt(tensor.shape.length);
                for (int dim : tensor.shape) {
                    out.writeInt(dim);
                }
                for (float value : tensor.data) {
                    out.writeFloat(value);
                }
            }

            out.flush();
            CRC32 crc = new CRC32();
            crc.update(bytes.toByteArray());
            out.writeInt((int) crc.getValue());
            return bytes.toByteArray();
        }

        private static void writeString(DataOutputStream out, String s) throws IOException {
            byte[] b = s.getBytes(StandardCharsets.UTF_8);
            out.writeInt(b.length);
            out.write(b);
        }
    }
}
