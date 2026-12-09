package use_case.gutenberg_import;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Small text-cleaning component reusable with real or fake Gutenberg downloads. */
public final class GutenbergTextCleaner {
    private static final Pattern START = Pattern.compile(
            "(?im)^\\*{3}\\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\\*{3}\\s*$");
    private static final Pattern END = Pattern.compile(
            "(?im)^\\*{3}\\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\\*{3}\\s*$");

    private GutenbergTextCleaner() {}

    /**
     * Removes the Project Gutenberg header and footer markers from a book's text.
     * Line endings are normalized to {@code \n}. If a complete start/end marker pair is not
     * found, the normalized text is returned trimmed but otherwise unchanged.
     *
     * @param text the raw book text
     * @return the cleaned, trimmed book text
     * @throws IllegalArgumentException if {@code text} is null
     */
    public static String clean(String text) {
        if (text == null) {
            throw new IllegalArgumentException("Book text cannot be null");
        }
        String normalized = text.replace("\r\n", "\n").replace('\r', '\n');
        Matcher start = START.matcher(normalized);
        if (!start.find()) {
            // Without recognized markers, preserve the input rather than deleting content.
            return normalized.trim();
        }
        Matcher end = END.matcher(normalized);
        if (!end.find(start.end())) {
            // An incomplete pair of markers is not safe to strip.
            return normalized.trim();
        }
        return normalized.substring(start.end(), end.start()).trim();
    }
}
