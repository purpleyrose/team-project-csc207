package entities;

import java.util.List;

/**
 * Rebuilds tokenizers from their saved vocabulary.
 */
public interface TokenizerFactory {

    /**
     * Creates a tokenizer from its type, vocabulary, and merge rules.
     *
     * @param type the tokenizer type, {@code "char"} or {@code "bpe"}
     * @param tokens the token strings in ID order
     * @param merges the BPE merge rules in the order they were learned; empty
     *               for a character-level tokenizer
     * @exception IllegalArgumentException if the type is not supported or the
     *                                     vocabulary is invalid
     * @return the created tokenizer
     */
    Tokenizer create(String type, List<String> tokens, List<int[]> merges)
            throws IllegalArgumentException;
}
