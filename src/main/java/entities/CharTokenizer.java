package entities;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

/** A character-level tokenizer in which every token is exactly one character. */
public class CharTokenizer implements Tokenizer {
    private final List<String> tokens;

    private final Map<Character, Integer> charToIdx;

    /**
     * Creates a tokenizer whose token IDs are the indices of {@code tokens}.
     *
     * @param tokens the vocabulary; each entry must be a single, distinct character
     * @throws IllegalArgumentException if a token is not one character or is repeated
     */
    public CharTokenizer(List<String> tokens) {
        this.tokens = List.copyOf(tokens); // Defensive copy
        HashMap<Character, Integer> map = new HashMap<>();
        for (int i = 0; i < this.tokens.size(); i++) {
            String token = this.tokens.get(i);
            if (token.length() != 1) {
                throw new IllegalArgumentException(
                        "Token " + i + " is not a single character: '" + token + "'");
            }
            Integer previous = map.put(token.charAt(0), i);
            if (previous != null) {
                throw new IllegalArgumentException("Duplicate character '" + token.charAt(0)
                        + "' at IDs " + previous + " and " + i);
            }
        }
        this.charToIdx = Collections.unmodifiableMap(map);


    }

    /**
     * Creates a {@code CharTokenizer} from the distinct characters in the provided text.
     *
     * <p>The resulting tokenizer contains one token for each unique character found in
     * {@code text}, ordered by the characters' natural ordering.
     *
     * @param text the source text used to build the tokenizer; must not be empty
     * @return a {@code CharTokenizer} containing one token per distinct character in {@code text}
     * @throws IllegalArgumentException if {@code text} is null or  empty
     */
    public static CharTokenizer fromText(String text) {
        if (text == null || text.isEmpty()) {
            throw new IllegalArgumentException(
                    "Cannot build a CharTokenizer from an empty string.");
        }

        TreeSet<Character> distinct = new TreeSet<>();
        for (int i = 0; i < text.length(); i++) {
            distinct.add(text.charAt(i));
        }
        List<String> tokens = new ArrayList<>();
        for (Character c : distinct) {
            tokens.add(String.valueOf(c));
        }
        return new CharTokenizer(tokens);
    }

    /**
     * Encodes the given text into an array of token indices.
     *
     * <p>Each character in {@code text} is looked up in this tokenizer's vocabulary,
     * and the corresponding index is stored in the returned array.
     *
     * @param text the text to encode
     * @return an array of token indices representing the characters in {@code text}
     * @throws NullPointerException if {@code text} is {@code null}
     * @throws IllegalArgumentException if {@code text} contains a character that is not in the
     *     tokenizer vocabulary
     */
    public int[] encode(String text) {
        int[] result = new int[text.length()];
        for (int i = 0; i < text.length(); i++) {
            Integer id = charToIdx.get(text.charAt(i));
            if (id == null) {
                throw new IllegalArgumentException("Character '" + text.charAt(i)
                        + "' at index " + i + " is not in the vocabulary");
            }
            result[i] = id;
        }
        return result;
    }

    /**
     * Decodes an array of token indices back into a string.
     *
     * <p>Each index in {@code indices} is used to retrieve the corresponding token
     * from this tokenizer's vocabulary, and the tokens are concatenated in order.
     *
     * @param indices the token indices to decode
     * @return the decoded string represented by {@code indices}
     * @throws NullPointerException if {@code indices} is {@code null}
     * @throws IndexOutOfBoundsException if any index is outside the tokenizer vocabulary range
     */
    public String decode(int[] indices) {
        StringBuilder sb = new StringBuilder();
        for (int i : indices) {
            sb.append(tokens.get(i));
        }
        return sb.toString();
    }

    /**
     * Decodes a single token index into its corresponding token string.
     *
     * <p>The provided {@code token} is used as an index into this tokenizer's
     * vocabulary.
     *
     * @param token the token index to decode
     * @return the token string associated with {@code token}
     * @throws IndexOutOfBoundsException if {@code token} is outside the tokenizer vocabulary range
     */
    public String decode(int token) {
        if (token < 0 || token >= tokens.size()) {
            throw new IndexOutOfBoundsException(
                    "Token " + token + " is outside the vocabulary range.");
        }
        return tokens.get(token);
    }

    @Override
    public String type() {
        return "char";
    }

    @Override
    public List<String> tokens() {
        return tokens;
    }

    @Override
    public List<int[]> merges() {
        return List.of();
    }
}
