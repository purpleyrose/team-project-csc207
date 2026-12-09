package entities;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;

/** Tests for {@link DefaultTokenizerFactory}. */
class DefaultTokenizerFactoryTest {

    private final TokenizerFactory factory = new DefaultTokenizerFactory();

    @Test
    void createsCharTokenizerWithTokensInIdOrder() {
        Tokenizer tokenizer = factory.create("char", List.of("b", "a", "\n"), List.of());

        assertInstanceOf(CharTokenizer.class, tokenizer);
        assertEquals("char", tokenizer.type());
        assertEquals(List.of("b", "a", "\n"), tokenizer.tokens());
    }

    @Test
    void rejectsBpeUntilItIsImplemented() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> factory.create("bpe", List.of("a", "b"), List.of()));
        assertEquals("Unsupported tokenizer type 'bpe'", e.getMessage());
    }

    @Test
    void passesOnCharTokenizerValidation() {
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> factory.create("char", List.of("a", "a"), List.of()));
        assertEquals("Duplicate character 'a' at IDs 0 and 1", e.getMessage());
    }
}
