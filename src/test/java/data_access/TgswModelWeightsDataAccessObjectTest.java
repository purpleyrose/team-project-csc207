package data_access;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import entities.Model;
import entities.ModelConfig;
import entities.Tokenizer;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import java.util.zip.CRC32;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import torch.NaiveTensorFactory;
import torch.Tensor;
import torch.TensorFactory;

/**
 * Tests for {@link TgswModelWeightsDataAccessObject}. Saved files are decoded
 * with a small reader written from {@code docs/weight-format.md}, independent
 * of the class under test.
 */
class TgswModelWeightsDataAccessObjectTest {

    private static final TensorFactory TENSORS = new NaiveTensorFactory();

    // Values from docs/weight-format.md, kept independent of the class under test.
    private static final int HEADER_LENGTH = 12;
    private static final int FOOTER_LENGTH = 4;
    private static final int I32 = 0;
    private static final int F32 = 1;
    private static final int STR = 2;

    @TempDir
    Path dir;

    // Saving never uses the factories, so these stubs fail if called.
    private final TgswModelWeightsDataAccessObject dao = new TgswModelWeightsDataAccessObject(
            (config, tokenizer, seed) -> fail("ModelFactory should not be used when saving"),
            (type, tokens, merges) -> fail("TokenizerFactory should not be used when saving"),
            TENSORS);

    // ------------------------------------------------------------------
    // Header and footer
    // ------------------------------------------------------------------

    @Test
    void fileStartsWithExactHeaderBytes() throws IOException {
        byte[] bytes = saveAndRead(sampleModel());

        byte[] expected = {
            0x54, 0x47, 0x53, 0x57,   // "TGSW"
            0x00, 0x00, 0x00, 0x01,   // version 1
            0x00, 0x00, 0x00, 0x00    // flags 0
        };
        assertArrayEquals(expected, Arrays.copyOf(bytes, HEADER_LENGTH));
    }

    @Test
    void footerIsCrc32OfEverythingBeforeIt() throws IOException {
        byte[] bytes = saveAndRead(sampleModel());

        CRC32 crc = new CRC32();
        int footerStart = bytes.length - FOOTER_LENGTH;
        crc.update(bytes, 0, footerStart);
        int footer = new DataInputStream(
                new ByteArrayInputStream(bytes, footerStart, FOOTER_LENGTH)).readInt();
        assertEquals((int) crc.getValue(), footer);
    }

    @Test
    void decoderConsumesFileExactlyUpToFooter() throws IOException {
        // Decoding checks that the footer is at the very end and nothing follows it.
        Decoded decoded = Decoded.parse(saveAndRead(sampleModel()));
        assertEquals(3, decoded.tensors.size());
    }

    // ------------------------------------------------------------------
    // Full model contents
    // ------------------------------------------------------------------

    @Test
    void savesCompleteModel() throws IOException {
        Decoded decoded = Decoded.parse(saveAndRead(sampleModel()));

        // Config: required keys in a fixed order, then optional keys that are present.
        assertEquals(List.of("architecture", "vocab_size", "context_length", "d_model", "n_layers",
                "n_heads", "d_ff", "learning_rate", "train_steps", "final_loss", "corpus_name"),
                new ArrayList<>(decoded.config.keySet()));
        assertConfig(decoded, "architecture", STR, "transformer");
        assertConfig(decoded, "vocab_size", I32, 4);
        assertConfig(decoded, "context_length", I32, 8);
        assertConfig(decoded, "d_model", I32, 2);
        assertConfig(decoded, "n_layers", I32, 1);
        assertConfig(decoded, "n_heads", I32, 1);
        assertConfig(decoded, "d_ff", I32, 8);
        assertConfig(decoded, "learning_rate", F32, 0.001f);
        assertConfig(decoded, "train_steps", I32, 500);
        assertConfig(decoded, "final_loss", F32, 1.25f);
        assertConfig(decoded, "corpus_name", STR, "Shakespeare sonnets");

        // Tokenizer.
        assertEquals("char", decoded.tokenizerType);
        assertEquals(List.of("a", "b", " ", "\n"), decoded.tokens);
        assertNull(decoded.merges);

        // Tensors: names in parameters() order, shapes, and every float bit-for-bit.
        assertEquals(List.of("embed.token", "lm_head.weight", "ln_final.gamma"),
                new ArrayList<>(decoded.tensors.keySet()));
        Map<String, Tensor> params = sampleModel().parameters();
        for (Map.Entry<String, Tensor> entry : params.entrySet()) {
            DecodedTensor t = decoded.tensors.get(entry.getKey());
            assertArrayEquals(entry.getValue().shape(), t.shape, entry.getKey());
            assertArrayEquals(entry.getValue().toArray(), t.data, entry.getKey());
        }
    }

    @Test
    void tensorsAreWrittenInParametersOrderNotSorted() throws IOException {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("z.last", vector(1f));
        params.put("a.first", vector(2f));
        params.put("m.middle", vector(3f));
        StubModel model = new StubModel(sampleConfig(), charTokenizer(), params);

        Decoded decoded = Decoded.parse(saveAndRead(model));
        assertEquals(List.of("z.last", "a.first", "m.middle"),
                new ArrayList<>(decoded.tensors.keySet()));
    }

    @Test
    void specialFloatValuesArePreservedExactly() throws IOException {
        float[] values = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -0.0f,
            Float.MIN_VALUE, Float.MAX_VALUE};
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("w", TENSORS.create(values, new int[] {2, 3}));
        StubModel model = new StubModel(sampleConfig(), charTokenizer(), params);

        DecodedTensor t = Decoded.parse(saveAndRead(model)).tensors.get("w");
        for (int i = 0; i < values.length; i++) {
            assertEquals(Float.floatToRawIntBits(values[i]), Float.floatToRawIntBits(t.data[i]),
                    "index " + i);
        }
    }

    @Test
    void rank3TensorIsRowMajor() throws IOException {
        float[] data = new float[2 * 3 * 4];
        for (int i = 0; i < data.length; i++) {
            data[i] = i;
        }
        Tensor tensor = TENSORS.create(data, new int[] {2, 3, 4});
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("cube", tensor);
        StubModel model = new StubModel(sampleConfig(), charTokenizer(), params);

        DecodedTensor t = Decoded.parse(saveAndRead(model)).tensors.get("cube");
        assertArrayEquals(new int[] {2, 3, 4}, t.shape);
        // Element [1][2][3] is at row-major offset 1*12 + 2*4 + 3 = 23.
        assertEquals(tensor.get(1, 2, 3), t.data[23]);
        assertArrayEquals(data, t.data);
    }

    // ------------------------------------------------------------------
    // Config
    // ------------------------------------------------------------------

    @Test
    void optionalConfigKeysAreOmittedWhenAbsent() throws IOException {
        StubConfig config = sampleConfig().withoutOptionalKeys();
        StubModel model = new StubModel(config, charTokenizer(), sampleParameters());

        Decoded decoded = Decoded.parse(saveAndRead(model));
        assertEquals(List.of("architecture", "vocab_size", "context_length", "d_model", "n_layers",
                "n_heads", "d_ff"),
                new ArrayList<>(decoded.config.keySet()));
    }

    @Test
    void savesArchitectureTheDaoDoesNotRecognise() throws IOException {
        // Supported architectures are ModelFactory's concern, not the file format's.
        StubModel model = new StubModel(sampleConfig().withArchitecture("lstm"), charTokenizer(),
                sampleParameters());

        Decoded decoded = Decoded.parse(saveAndRead(model));
        assertConfig(decoded, "architecture", STR, "lstm");
    }

    @Test
    void rejectsNullArchitecture() throws IOException {
        StubModel model = new StubModel(sampleConfig().withArchitecture(null), charTokenizer(),
                sampleParameters());
        assertThrows(NullPointerException.class,
                () -> dao.save(dir.resolve("m.tgsw").toString(), model));
        assertEquals(List.of(), listDir());
    }

    @Test
    void rejectsArchitectureWithUnpairedSurrogate() {
        StubModel model = new StubModel(sampleConfig().withArchitecture("\uD800"), charTokenizer(),
                sampleParameters());
        assertRejected(model,
                "Config value 'architecture' is not valid Unicode (unpaired surrogate at index 0)");
    }

    @Test
    void someOptionalKeysCanBePresentWithoutOthers() throws IOException {
        StubConfig config =
                sampleConfig().withoutOptionalKeys().withTrainSteps(42).withCorpusName("");
        StubModel model = new StubModel(config, charTokenizer(), sampleParameters());

        Decoded decoded = Decoded.parse(saveAndRead(model));
        assertConfig(decoded, "train_steps", I32, 42);
        assertConfig(decoded, "corpus_name", STR, "");
        assertFalse(decoded.config.containsKey("learning_rate"));
        assertFalse(decoded.config.containsKey("final_loss"));
    }

    // ------------------------------------------------------------------
    // Tokenizer
    // ------------------------------------------------------------------

    @Test
    void tokensAreWrittenAsLengthPrefixedUtf8() throws IOException {
        // Multi-byte characters: 2 bytes (é, ſ), 3 bytes (€), 4 bytes (emoji), and empty.
        List<String> tokens = List.of("é", "ſ", "€", "😀", "", "a");
        StubTokenizer tokenizer = new StubTokenizer("char", tokens, List.of());
        StubModel model =
                new StubModel(configWithVocab(tokens.size()), tokenizer, sampleParameters());

        byte[] bytes = saveAndRead(model);
        Decoded decoded = Decoded.parse(bytes);
        assertEquals(tokens, decoded.tokens);

        // Check the raw bytes for "€" directly: length 3, then E2 82 AC.
        byte[] euro = {0x00, 0x00, 0x00, 0x03, (byte) 0xE2, (byte) 0x82, (byte) 0xAC};
        assertTrue(indexOf(bytes, euro) >= 0,
                "expected '€' encoded as 3 UTF-8 bytes with a length prefix");
    }

    @Test
    void bpeTokenizerWritesMergesInOrder() throws IOException {
        List<String> tokens = List.of("a", "b", "c", "ab", "abc");
        List<int[]> merges = List.of(new int[] {0, 1}, new int[] {3, 2});
        StubTokenizer tokenizer = new StubTokenizer("bpe", tokens, merges);
        StubModel model =
                new StubModel(configWithVocab(tokens.size()), tokenizer, sampleParameters());

        Decoded decoded = Decoded.parse(saveAndRead(model));
        assertEquals("bpe", decoded.tokenizerType);
        assertEquals(tokens, decoded.tokens);
        assertEquals(2, decoded.merges.size());
        assertArrayEquals(new int[] {0, 1}, decoded.merges.get(0));
        assertArrayEquals(new int[] {3, 2}, decoded.merges.get(1));
    }

    @Test
    void bpeTokenizerWithNoMergesWritesZeroCount() throws IOException {
        StubTokenizer tokenizer = new StubTokenizer("bpe", List.of("a", "b", "c", "d"), List.of());
        StubModel model = new StubModel(sampleConfig(), tokenizer, sampleParameters());

        Decoded decoded = Decoded.parse(saveAndRead(model));
        assertNotNull(decoded.merges);
        assertTrue(decoded.merges.isEmpty());
    }

    // ------------------------------------------------------------------
    // File behaviour
    // ------------------------------------------------------------------

    @Test
    void savingTwiceProducesIdenticalBytes() throws IOException {
        Path first = dir.resolve("first.tgsw");
        Path second = dir.resolve("second.tgsw");
        dao.save(first.toString(), sampleModel());
        dao.save(second.toString(), sampleModel());

        assertArrayEquals(Files.readAllBytes(first), Files.readAllBytes(second));
    }

    @Test
    void saveReplacesExistingFile() throws IOException {
        Path target = dir.resolve("model.tgsw");
        Files.write(target, "old contents".getBytes(StandardCharsets.UTF_8));

        dao.save(target.toString(), sampleModel());

        Decoded.parse(Files.readAllBytes(target));
        assertEquals(List.of("model.tgsw"), listDir());
    }

    @Test
    void failureDuringWriteLeavesExistingFileUntouchedAndNoTempFile() throws IOException {
        Path target = dir.resolve("model.tgsw");
        byte[] old = "old contents".getBytes(StandardCharsets.UTF_8);
        Files.write(target, old);

        // A broken tensor whose data does not match its shape fails partway through writing.
        LinkedHashMap<String, Tensor> params = sampleParameters();
        params.put("broken", fakeTensor(new int[] {2, 2}, new float[] {1f, 2f, 3f}));
        StubModel model = new StubModel(sampleConfig(), charTokenizer(), params);

        assertThrows(IllegalArgumentException.class, () -> dao.save(target.toString(), model));
        assertArrayEquals(old, Files.readAllBytes(target));
        assertEquals(List.of("model.tgsw"), listDir());
    }

    // ------------------------------------------------------------------
    // Invalid models
    // ------------------------------------------------------------------

    @Test
    void rejectsVocabSizeMismatch() {
        StubModel model = new StubModel(configWithVocab(5), charTokenizer(), sampleParameters());
        assertRejected(model, "Tokenizer has 4 tokens but vocab_size is 5");
    }

    @Test
    void rejectsUnknownTokenizerType() {
        StubTokenizer tokenizer = new StubTokenizer("word", List.of("a", "b", "c", "d"), List.of());
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Unknown tokenizer type 'word'");
    }

    @Test
    void rejectsNullToken() {
        StubTokenizer tokenizer =
                new StubTokenizer("char", Arrays.asList("a", null, "c", "d"), List.of());
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Token 1 is null");
    }

    @Test
    void rejectsCharTokenizerWithMerges() {
        StubTokenizer tokenizer = new StubTokenizer("char", List.of("a", "b", "c", "d"),
                List.<int[]>of(new int[] {0, 1}));
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "A char tokenizer must not have merges");
    }

    @Test
    void rejectsMergeThatIsNotPair() {
        StubTokenizer tokenizer = new StubTokenizer("bpe", List.of("a", "b", "c", "d"),
                List.<int[]>of(new int[] {0, 1, 2}));
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Merge 0 is not a pair of token IDs");
    }

    @Test
    void rejectsMergeWithOutOfRangeTokenId() {
        StubTokenizer tokenizer = new StubTokenizer("bpe", List.of("a", "b", "c", "d"),
                List.<int[]>of(new int[] {0, 4}));
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Merge 0 refers to token ID 4, outside [0, 4)");
    }

    @Test
    void rejectsModelWithNoParameters() {
        StubModel model = new StubModel(sampleConfig(), charTokenizer(), new LinkedHashMap<>());
        assertRejected(model, "Model has no parameters to save");
    }

    @Test
    void rejectsEmptyTensorName() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("", vector(1f));
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor name must be non-empty");
    }

    @Test
    void rejectsRankZeroTensor() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("scalar", fakeTensor(new int[0], new float[] {1f}));
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor 'scalar' has rank 0");
    }

    @Test
    void rejectsTensorWithZeroDimension() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("embed.token", fakeTensor(new int[] {0, 64}, new float[0]));
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor 'embed.token' has invalid shape [0, 64]");
    }

    @Test
    void rejectsNullMerge() {
        StubTokenizer tokenizer = new StubTokenizer("bpe", List.of("a", "b", "c", "d"),
                Arrays.asList((int[]) null));
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Merge 0 is not a pair of token IDs");
    }

    @Test
    void rejectsMergeWithNegativeTokenId() {
        StubTokenizer tokenizer = new StubTokenizer("bpe", List.of("a", "b", "c", "d"),
                List.<int[]>of(new int[] {-1, 0}));
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Merge 0 refers to token ID -1, outside [0, 4)");
    }

    @Test
    void rejectsNullTensorName() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put(null, vector(1f));
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor name must be non-empty");
    }

    @Test
    void rejectsNullTensor() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("w", null);
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor 'w' is null");
    }

    @Test
    void rejectsTensorWhoseDataDoesNotMatchItsShape() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("broken", fakeTensor(new int[] {2, 2}, new float[] {1f, 2f, 3f}));
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor 'broken' has 3 elements but its shape needs 4");
    }

    // ---- unpaired surrogates (would otherwise be silently saved as '?') ----

    @Test
    void rejectsTokenWithLoneHighSurrogate() {
        // A tokenizer splitting an emoji with charAt produces these halves.
        String emoji = "😀";
        List<String> tokens =
                List.of(String.valueOf(emoji.charAt(0)), String.valueOf(emoji.charAt(1)), "a");
        StubTokenizer tokenizer = new StubTokenizer("char", tokens, List.of());
        assertRejected(new StubModel(configWithVocab(3), tokenizer, sampleParameters()),
                "Token 0 is not valid Unicode (unpaired surrogate at index 0)");
    }

    @Test
    void rejectsTokenWithLoneLowSurrogate() {
        List<String> tokens = List.of("a", "x" + (char) 0xDE00, "c", "d");
        StubTokenizer tokenizer = new StubTokenizer("char", tokens, List.of());
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Token 1 is not valid Unicode (unpaired surrogate at index 1)");
    }

    @Test
    void rejectsHighSurrogateAtEndOfToken() {
        List<String> tokens = List.of("a", "b", "c", "d" + (char) 0xD83D);
        StubTokenizer tokenizer = new StubTokenizer("char", tokens, List.of());
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Token 3 is not valid Unicode (unpaired surrogate at index 1)");
    }

    @Test
    void rejectsHighSurrogateFollowedByOrdinaryCharacter() {
        List<String> tokens = List.of("a", "b", (char) 0xD83D + "x", "d");
        StubTokenizer tokenizer = new StubTokenizer("char", tokens, List.of());
        assertRejected(new StubModel(sampleConfig(), tokenizer, sampleParameters()),
                "Token 2 is not valid Unicode (unpaired surrogate at index 0)");
    }

    @Test
    void rejectsTensorNameWithUnpairedSurrogate() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("w\uD800", vector(1f));
        assertRejected(new StubModel(sampleConfig(), charTokenizer(), params),
                "Tensor name 'w\uD800' is not valid Unicode (unpaired surrogate at index 1)");
    }

    @Test
    void rejectsCorpusNameWithUnpairedSurrogate() {
        StubConfig config = sampleConfig().withoutOptionalKeys()
                .withCorpusName(String.valueOf((char) 0xDC00));
        assertRejected(new StubModel(config, charTokenizer(), sampleParameters()),
                "Config value 'corpus_name' is not valid Unicode (unpaired surrogate at index 0)");
    }

    // ---- negative config values ----

    @Test
    void rejectsNegativeRequiredConfigValue() {
        StubConfig config = sampleConfig().withoutOptionalKeys().withContextLength(-5);
        assertRejected(new StubModel(config, charTokenizer(), sampleParameters()),
                "Config value 'context_length' must not be negative, got -5");
    }

    @Test
    void rejectsNegativeTrainSteps() {
        StubConfig config = sampleConfig().withoutOptionalKeys().withTrainSteps(-1);
        assertRejected(new StubModel(config, charTokenizer(), sampleParameters()),
                "Config value 'train_steps' must not be negative, got -1");
    }

    @Test
    void acceptsZeroForSizesSimpleModelDoesNotUse() throws IOException {
        // For example, a bigram model has no layers, heads, or feed-forward block.
        StubConfig config = sampleConfig().withoutOptionalKeys().withBlockSizes(0, 0, 0);
        Decoded decoded = Decoded.parse(
                saveAndRead(new StubModel(config, charTokenizer(), sampleParameters())));
        assertConfig(decoded, "n_layers", I32, 0);
        assertConfig(decoded, "n_heads", I32, 0);
        assertConfig(decoded, "d_ff", I32, 0);
    }

    // ---- strings longer than writeUTF allows ----

    @Test
    void writesStringsLongerThan65535Bytes() throws IOException {
        String longName = "é".repeat(40_000);   // 80,000 UTF-8 bytes
        StubConfig config = sampleConfig().withoutOptionalKeys().withCorpusName(longName);
        Decoded decoded = Decoded.parse(
                saveAndRead(new StubModel(config, charTokenizer(), sampleParameters())));
        assertConfig(decoded, "corpus_name", STR, longName);
    }

    // ---- target path ----

    @Test
    void rejectsEmptyDirectoryAsTarget() throws IOException {
        Path target = Files.createDirectory(dir.resolve("models"));
        IOException e = assertThrows(IOException.class,
                () -> dao.save(target.toString(), sampleModel()));
        assertTrue(e.getMessage().endsWith("is a directory"), e.getMessage());
        assertTrue(Files.isDirectory(target), "directory must not be replaced");
        assertEquals(List.of("models"), listDir());
    }

    @Test
    void rejectsNonEmptyDirectoryAsTarget() throws IOException {
        Path target = Files.createDirectory(dir.resolve("models"));
        Files.createFile(target.resolve("keep.txt"));
        IOException e = assertThrows(IOException.class,
                () -> dao.save(target.toString(), sampleModel()));
        assertTrue(e.getMessage().endsWith("is a directory"), e.getMessage());
        assertTrue(Files.exists(target.resolve("keep.txt")));
    }

    @Test
    void missingParentDirectoryIsAnIoException() {
        Path target = dir.resolve("no-such-folder").resolve("model.tgsw");
        assertThrows(IOException.class, () -> dao.save(target.toString(), sampleModel()));
    }

    // ---- model is read exactly once ----

    @Test
    void readsModelExactlyOnce() throws IOException {
        CountingTokenizer tokenizer = new CountingTokenizer();
        CountingModel model = new CountingModel(sampleConfig(), tokenizer, sampleParameters());

        final Decoded decoded = Decoded.parse(saveAndRead(model));

        assertEquals(1, model.configCalls);
        assertEquals(1, model.tokenizerCalls);
        assertEquals(1, model.parametersCalls);
        assertEquals(1, tokenizer.typeCalls);
        assertEquals(1, tokenizer.tokensCalls);
        assertEquals(1, tokenizer.mergesCalls);
        // A second call would have returned 5 tokens and failed validation; the
        // file holds what was validated on the first call.
        assertEquals(List.of("a", "b", "c", "d"), decoded.tokens);
    }

    @Test
    void rejectsNullConfig() {
        StubModel model = new StubModel(null, charTokenizer(), sampleParameters());
        assertThrows(NullPointerException.class,
                () -> dao.save(dir.resolve("m.tgsw").toString(), model));
    }

    @Test
    void rejectsNullModel() {
        assertThrows(NullPointerException.class,
                () -> dao.save(dir.resolve("m.tgsw").toString(), null));
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    private byte[] saveAndRead(Model model) throws IOException {
        Path file = dir.resolve("model.tgsw");
        dao.save(file.toString(), model);
        return Files.readAllBytes(file);
    }

    /** Asserts the save is rejected with the given message and nothing is left on disk. */
    private void assertRejected(Model model, String message) {
        Path target = dir.resolve("model.tgsw");
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> dao.save(target.toString(), model));
        assertEquals(message, e.getMessage());
        try {
            assertEquals(List.of(), listDir());
        } catch (IOException io) {
            fail(io);
        }
    }

    private List<String> listDir() throws IOException {
        try (Stream<Path> files = Files.list(dir)) {
            return files.map(p -> p.getFileName().toString()).sorted().collect(Collectors.toList());
        }
    }

    private static void assertConfig(Decoded decoded, String key, int tag, Object value) {
        ConfigValue v = decoded.config.get(key);
        assertNotNull(v, "missing config key " + key);
        assertEquals(tag, v.tag, "tag of " + key);
        assertEquals(value, v.value, "value of " + key);
    }

    private static int indexOf(byte[] haystack, byte[] needle) {
        outer:
        for (int i = 0; i <= haystack.length - needle.length; i++) {
            for (int j = 0; j < needle.length; j++) {
                if (haystack[i + j] != needle[j]) {
                    continue outer;
                }
            }
            return i;
        }
        return -1;
    }

    // ---- sample data ----

    private static StubModel sampleModel() {
        return new StubModel(sampleConfig(), charTokenizer(), sampleParameters());
    }

    private static StubConfig sampleConfig() {
        return configWithVocab(4);
    }

    private static StubConfig configWithVocab(int vocabSize) {
        return new StubConfig(vocabSize, 8, 2, 1, 1, 8,
                OptionalDouble.of(0.001), OptionalInt.of(500), OptionalDouble.of(1.25),
                Optional.of("Shakespeare sonnets"));
    }

    private static StubTokenizer charTokenizer() {
        return new StubTokenizer("char", List.of("a", "b", " ", "\n"), List.of());
    }

    private static LinkedHashMap<String, Tensor> sampleParameters() {
        LinkedHashMap<String, Tensor> params = new LinkedHashMap<>();
        params.put("embed.token", TENSORS.create(
                new float[] {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f},
                new int[] {4, 2}));
        params.put("lm_head.weight", TENSORS.create(
                new float[] {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f}, new int[] {2, 4}));
        params.put("ln_final.gamma", TENSORS.create(new float[] {1f, 1f}, new int[] {2}));
        return params;
    }

    private static Tensor vector(float... values) {
        return TENSORS.create(values, new int[] {values.length});
    }

    /**
     * A tensor that only answers {@code shape()} and {@code toArray()}, for
     * shapes and inconsistencies a real tensor would refuse to construct.
     */
    private static Tensor fakeTensor(int[] shape, float[] data) {
        return (Tensor) Proxy.newProxyInstance(Tensor.class.getClassLoader(),
                new Class<?>[] {Tensor.class},
                (proxy, method, args) -> {
                    switch (method.getName()) {
                        case "shape":
                            return shape.clone();
                        case "rank":
                            return shape.length;
                        case "toArray":
                            return data.clone();
                        default:
                            throw new UnsupportedOperationException(method.getName());
                    }
                });
    }

    // ---- stubs ----

    private static final class StubModel implements Model {
        private final ModelConfig config;
        private final Tokenizer tokenizer;
        private final LinkedHashMap<String, Tensor> parameters;

        StubModel(ModelConfig config, Tokenizer tokenizer,
                LinkedHashMap<String, Tensor> parameters) {
            this.config = config;
            this.tokenizer = tokenizer;
            this.parameters = parameters;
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
        public void loadParameters(Map<String, Tensor> parameters) {
            throw new UnsupportedOperationException();
        }
    }

    private static final class StubConfig implements ModelConfig {
        private final int vocabSize;
        private int contextLength;
        private final int modelDim;
        private int numLayers;
        private int numHeads;
        private int feedForwardDim;
        private OptionalDouble learningRate;
        private OptionalInt trainSteps;
        private OptionalDouble finalLoss;
        private Optional<String> corpusName;
        private String architecture = "transformer";

        StubConfig(int vocabSize, int contextLength, int modelDim, int numLayers, int numHeads,
                   int feedForwardDim, OptionalDouble learningRate, OptionalInt trainSteps,
                   OptionalDouble finalLoss,
                   Optional<String> corpusName) {
            this.vocabSize = vocabSize;
            this.contextLength = contextLength;
            this.modelDim = modelDim;
            this.numLayers = numLayers;
            this.numHeads = numHeads;
            this.feedForwardDim = feedForwardDim;
            this.learningRate = learningRate;
            this.trainSteps = trainSteps;
            this.finalLoss = finalLoss;
            this.corpusName = corpusName;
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

        // The with... methods change this config and return it, so a test can
        // start from sampleConfig() and set only the values it is about.

        StubConfig withArchitecture(String architecture) {
            this.architecture = architecture;
            return this;
        }

        StubConfig withContextLength(int contextLength) {
            this.contextLength = contextLength;
            return this;
        }

        /** Sets the sizes a simple model (such as a bigram model) does not use. */
        StubConfig withBlockSizes(int numLayers, int numHeads, int feedForwardDim) {
            this.numLayers = numLayers;
            this.numHeads = numHeads;
            this.feedForwardDim = feedForwardDim;
            return this;
        }

        StubConfig withoutOptionalKeys() {
            this.learningRate = OptionalDouble.empty();
            this.trainSteps = OptionalInt.empty();
            this.finalLoss = OptionalDouble.empty();
            this.corpusName = Optional.empty();
            return this;
        }

        StubConfig withTrainSteps(int trainSteps) {
            this.trainSteps = OptionalInt.of(trainSteps);
            return this;
        }

        StubConfig withCorpusName(String corpusName) {
            this.corpusName = Optional.of(corpusName);
            return this;
        }

        @Override
        public String getArchitecture() {
            return architecture;
        }
    }

    private static final class StubTokenizer implements Tokenizer {
        private final String type;
        private final List<String> tokens;
        private final List<int[]> merges;

        StubTokenizer(String type, List<String> tokens, List<int[]> merges) {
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

    /** Counts calls, and returns different data after the first call to each method. */
    private static final class CountingTokenizer implements Tokenizer {
        int typeCalls;
        int tokensCalls;
        int mergesCalls;

        @Override
        public String type() {
            return typeCalls++ == 0 ? "char" : "word";
        }

        @Override
        public List<String> tokens() {
            return tokensCalls++ == 0
                    ? List.of("a", "b", "c", "d") : List.of("a", "b", "c", "d", "e");
        }

        @Override
        public List<int[]> merges() {
            return mergesCalls++ == 0 ? List.of() : List.<int[]>of(new int[] {0, 1});
        }
    }

    private static final class CountingModel implements Model {
        private final ModelConfig config;
        private final Tokenizer tokenizer;
        private final LinkedHashMap<String, Tensor> parameters;
        int configCalls;
        int tokenizerCalls;
        int parametersCalls;

        CountingModel(ModelConfig config, Tokenizer tokenizer,
                LinkedHashMap<String, Tensor> parameters) {
            this.config = config;
            this.tokenizer = tokenizer;
            this.parameters = parameters;
        }

        @Override
        public LinkedHashMap<String, Tensor> parameters() {
            parametersCalls++;
            return parameters;
        }

        @Override
        public ModelConfig config() {
            configCalls++;
            return config;
        }

        @Override
        public Tokenizer tokenizer() {
            tokenizerCalls++;
            return tokenizer;
        }

        @Override
        public void loadParameters(Map<String, Tensor> weights) {
            throw new UnsupportedOperationException("not needed in these tests");
        }
    }

    // ---- independent decoder, written from docs/weight-format.md ----

    private static final class ConfigValue {
        final int tag;
        final Object value;

        ConfigValue(int tag, Object value) {
            this.tag = tag;
            this.value = value;
        }
    }

    private static final class DecodedTensor {
        final int[] shape;
        final float[] data;

        DecodedTensor(int[] shape, float[] data) {
            this.shape = shape;
            this.data = data;
        }
    }

    private static final class Decoded {
        final Map<String, ConfigValue> config = new LinkedHashMap<>();
        String tokenizerType;
        final List<String> tokens = new ArrayList<>();
        List<int[]> merges;
        final Map<String, DecodedTensor> tensors = new LinkedHashMap<>();

        /**
         * Parses a whole file and fails the test if the layout is wrong, the
         * checksum does not match, or bytes remain after the footer.
         */
        static Decoded parse(byte[] bytes) throws IOException {
            DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes));

            byte[] expectedMagic = "TGSW".getBytes(StandardCharsets.US_ASCII);
            byte[] magic = new byte[expectedMagic.length];
            in.readFully(magic);
            assertArrayEquals(expectedMagic, magic, "magic");
            assertEquals(1, in.readInt(), "version");
            assertEquals(0, in.readInt(), "flags");

            Decoded d = new Decoded();
            int entryCount = in.readInt();
            for (int i = 0; i < entryCount; i++) {
                String key = readString(in);
                int tag = in.readUnsignedByte();
                Object value;
                switch (tag) {
                    case I32:
                        value = in.readInt();
                        break;
                    case F32:
                        value = in.readFloat();
                        break;
                    case STR:
                        value = readString(in);
                        break;
                    default:
                        throw new AssertionError("unknown config tag " + tag + " for " + key);
                }
                assertNull(d.config.put(key, new ConfigValue(tag, value)),
                        "duplicate config key " + key);
            }

            d.tokenizerType = readString(in);
            int vocabSize = in.readInt();
            for (int i = 0; i < vocabSize; i++) {
                d.tokens.add(readString(in));
            }
            if ("bpe".equals(d.tokenizerType)) {
                int mergeCount = in.readInt();
                d.merges = new ArrayList<>();
                for (int i = 0; i < mergeCount; i++) {
                    d.merges.add(new int[] {in.readInt(), in.readInt()});
                }
            }

            int tensorCount = in.readInt();
            for (int i = 0; i < tensorCount; i++) {
                String name = readString(in);
                int rank = in.readInt();
                assertTrue(rank >= 1, "rank of " + name);
                int[] shape = new int[rank];
                int size = 1;
                for (int j = 0; j < rank; j++) {
                    shape[j] = in.readInt();
                    assertTrue(shape[j] >= 1, "dimension of " + name);
                    size *= shape[j];
                }
                float[] data = new float[size];
                for (int j = 0; j < size; j++) {
                    data[j] = in.readFloat();
                }
                assertNull(d.tensors.put(name, new DecodedTensor(shape, data)),
                        "duplicate tensor " + name);
            }

            int consumed = bytes.length - in.available();
            assertEquals(bytes.length - FOOTER_LENGTH, consumed,
                    "footer must be exactly the last bytes");
            CRC32 crc = new CRC32();
            crc.update(bytes, 0, consumed);
            assertEquals((int) crc.getValue(), in.readInt(), "checksum");
            assertThrows(EOFException.class, in::readByte, "data after footer");

            // The tokenizer's vocab size must match the config, as the loader will require.
            ConfigValue vocab = d.config.get("vocab_size");
            assertNotNull(vocab, "vocab_size");
            assertEquals(vocab.value, d.tokens.size(), "tokenizer size vs vocab_size");
            return d;
        }

        private static String readString(DataInputStream in) throws IOException {
            int length = in.readInt();
            assertTrue(length >= 0, "string length");
            byte[] b = new byte[length];
            in.readFully(b);
            return new String(b, StandardCharsets.UTF_8);
        }
    }

}
