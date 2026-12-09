package entities;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Unit tests for {@link CharTokenizer}. */
class CharTokenizerTest {

    // ---------------------------------------------------------------------
    // Constructor
    // ---------------------------------------------------------------------

    @Test
    void constructorKeepsTokensInGivenOrder() {
        CharTokenizer tok = new CharTokenizer(List.of("c", "a", "b"));

        assertEquals(List.of("c", "a", "b"), tok.tokens());
    }

    @Test
    void constructorAcceptsEmptyVocabulary() {
        CharTokenizer tok = new CharTokenizer(List.of());

        assertTrue(tok.tokens().isEmpty());
        assertArrayEquals(new int[0], tok.encode(""));
    }

    @Test
    void constructorRejectsMultiCharacterToken() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> new CharTokenizer(List.of("a", "bc")));

        assertTrue(e.getMessage().contains("Token 1"), e.getMessage());
    }

    @Test
    void constructorRejectsEmptyStringToken() {
        assertThrows(IllegalArgumentException.class,
                () -> new CharTokenizer(List.of("a", "")));
    }

    @Test
    void constructorRejectsDuplicateCharacters() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> new CharTokenizer(List.of("a", "b", "a")));

        assertTrue(e.getMessage().contains("IDs 0 and 2"), e.getMessage());
    }

    @Test
    void constructorRejectsNullListAndNullToken() {
        assertThrows(NullPointerException.class, () -> new CharTokenizer(null));
        assertThrows(NullPointerException.class,
                () -> new CharTokenizer(Arrays.asList("a", null)));
    }

    @Test
    void constructorMakesDefensiveCopy() {
        List<String> source = new ArrayList<>(List.of("a", "b"));
        CharTokenizer tok = new CharTokenizer(source);

        source.add("c");
        source.set(0, "z");

        assertEquals(List.of("a", "b"), tok.tokens());
        assertArrayEquals(new int[] {0, 1}, tok.encode("ab"));
    }

    @Test
    void tokensListCannotBeModified() {
        CharTokenizer tok = new CharTokenizer(List.of("a", "b"));

        assertThrows(UnsupportedOperationException.class, () -> tok.tokens().add("c"));
    }

    // ---------------------------------------------------------------------
    // fromText
    // ---------------------------------------------------------------------

    @Test
    void fromTextBuildsSortedDistinctVocabulary() {
        CharTokenizer tok = CharTokenizer.fromText("hello");

        assertEquals(List.of("e", "h", "l", "o"), tok.tokens());
    }

    @Test
    void fromTextIncludesWhitespacePunctuationAndCase() {
        CharTokenizer tok = CharTokenizer.fromText("Hi, hi!\n");

        // Sorted by char value: '\n' < ' ' < '!' < ',' < 'H' < 'h' < 'i'
        assertEquals(List.of("\n", " ", "!", ",", "H", "h", "i"), tok.tokens());
    }

    @Test
    void fromTextWithOneRepeatedCharacterGivesOneToken() {
        assertEquals(List.of("z"), CharTokenizer.fromText("zzzz").tokens());
    }

    @Test
    void fromTextRejectsEmptyAndNull() {
        assertThrows(IllegalArgumentException.class, () -> CharTokenizer.fromText(""));
        assertThrows(IllegalArgumentException.class, () -> CharTokenizer.fromText(null));
    }

    // ---------------------------------------------------------------------
    // encode
    // ---------------------------------------------------------------------

    @Test
    void encodeMapsEachCharacterToItsId() {
        CharTokenizer tok = CharTokenizer.fromText("hello"); // e=0 h=1 l=2 o=3

        assertArrayEquals(new int[] {1, 0, 2, 2, 3}, tok.encode("hello"));
        assertArrayEquals(new int[] {3, 2, 0}, tok.encode("ole"));
    }

    @Test
    void encodeUsesIdsFromTheGivenTokenOrder() {
        CharTokenizer tok = new CharTokenizer(List.of("z", "y", "x"));

        assertArrayEquals(new int[] {2, 1, 0}, tok.encode("xyz"));
    }

    @Test
    void encodeEmptyStringGivesEmptyArray() {
        assertArrayEquals(new int[0], CharTokenizer.fromText("abc").encode(""));
    }

    @Test
    void encodeRejectsUnknownCharacterAndNamesIt() {
        CharTokenizer tok = CharTokenizer.fromText("abc");

        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> tok.encode("abd"));

        assertTrue(e.getMessage().contains("'d'"), e.getMessage());
        assertTrue(e.getMessage().contains("index 2"), e.getMessage());
    }

    @Test
    void encodeIsCaseSensitive() {
        CharTokenizer tok = CharTokenizer.fromText("abc");

        assertThrows(IllegalArgumentException.class, () -> tok.encode("A"));
    }

    @Test
    void encodeRejectsNull() {
        assertThrows(NullPointerException.class, () -> CharTokenizer.fromText("a").encode(null));
    }

    // ---------------------------------------------------------------------
    // decode(int[])
    // ---------------------------------------------------------------------

    @Test
    void decodeArrayConcatenatesTokens() {
        CharTokenizer tok = CharTokenizer.fromText("hello"); // e=0 h=1 l=2 o=3

        assertEquals("hello", tok.decode(new int[] {1, 0, 2, 2, 3}));
    }

    @Test
    void decodeEmptyArrayGivesEmptyString() {
        assertEquals("", CharTokenizer.fromText("abc").decode(new int[0]));
    }

    @Test
    void decodeArrayRejectsOutOfRangeIds() {
        CharTokenizer tok = CharTokenizer.fromText("abc");

        assertThrows(IndexOutOfBoundsException.class, () -> tok.decode(new int[] {0, 3}));
        assertThrows(IndexOutOfBoundsException.class, () -> tok.decode(new int[] {-1}));
    }

    @Test
    void decodeArrayRejectsNull() {
        assertThrows(NullPointerException.class,
                () -> CharTokenizer.fromText("a").decode((int[]) null));
    }

    // ---------------------------------------------------------------------
    // decode(int)
    // ---------------------------------------------------------------------

    @Test
    void decodeSingleIdReturnsThatToken() {
        CharTokenizer tok = CharTokenizer.fromText("abc");

        assertEquals("a", tok.decode(0));
        assertEquals("c", tok.decode(2));
    }

    @Test
    void decodeSingleIdRejectsOutOfRangeWithMessage() {
        CharTokenizer tok = CharTokenizer.fromText("abc");

        IndexOutOfBoundsException e = assertThrows(IndexOutOfBoundsException.class,
                () -> tok.decode(3));
        assertTrue(e.getMessage().contains("Token 3"), e.getMessage());
        assertThrows(IndexOutOfBoundsException.class, () -> tok.decode(-1));
    }

    // ---------------------------------------------------------------------
    // Round trips
    // ---------------------------------------------------------------------

    @Test
    void encodeThenDecodeReturnsOriginalText() {
        String text = "To be, or not to be:\nthat is the question.";
        CharTokenizer tok = CharTokenizer.fromText(text);

        assertEquals(text, tok.decode(tok.encode(text)));
    }

    @Test
    void roundTripWorksForNonAsciiAndEmoji() {
        // An emoji is two Java chars (a surrogate pair); each half becomes its own token.
        String text = "café 🙂";
        CharTokenizer tok = CharTokenizer.fromText(text);

        assertEquals(text.length(), tok.encode(text).length);
        assertEquals(text, tok.decode(tok.encode(text)));
    }

    @Test
    void decodeThenEncodeReturnsOriginalIds() {
        CharTokenizer tok = CharTokenizer.fromText("abcdef");
        int[] ids = {5, 0, 3, 3, 1};

        assertArrayEquals(ids, tok.encode(tok.decode(ids)));
    }

    @Test
    void tokenizerRebuiltFromItsTokensBehavesTheSame() {
        // This is how a saved tokenizer gets loaded back.
        CharTokenizer original = CharTokenizer.fromText("hello world");
        CharTokenizer reloaded = new CharTokenizer(original.tokens());

        assertEquals(original.tokens(), reloaded.tokens());
        assertArrayEquals(original.encode("low"), reloaded.encode("low"));
    }

    // ---------------------------------------------------------------------
    // Tokenizer interface
    // ---------------------------------------------------------------------

    @Test
    void typeIsChar() {
        assertEquals("char", CharTokenizer.fromText("a").type());
    }

    @Test
    void mergesIsEmpty() {
        assertTrue(CharTokenizer.fromText("abc").merges().isEmpty());
    }
}
