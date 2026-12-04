package data_access;

import use_case.export_text.GeneratedTextWriter;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.LinkOption;
import java.nio.file.StandardCopyOption;

/** Writes generated text to a local file. */
public final class LocalGeneratedTextWriter implements GeneratedTextWriter {
    private final GeneratedTextWriter writeContents;

    public LocalGeneratedTextWriter() {
        this((path, text) -> Files.writeString(path, text, StandardCharsets.UTF_8));
    }

    LocalGeneratedTextWriter(GeneratedTextWriter writeContents) {
        this.writeContents = writeContents;
    }

    @Override
    public void write(Path destination, String displayedText) throws IOException {
        Path target = destination.toAbsolutePath();
        if (Files.exists(target, LinkOption.NOFOLLOW_LINKS)) {
            target = target.toRealPath();
            if (!Files.isRegularFile(target) || !Files.isWritable(target)) {
                throw new IOException("Choose a writable file for the export: " + target);
            }
        }

        Path temp = Files.createTempFile(target.getParent(), ".generated-text-", ".tmp");
        boolean published = false;
        try {
            writeContents.write(temp, displayedText);
            Files.move(temp, target, StandardCopyOption.ATOMIC_MOVE);
            published = true;
        } finally {
            if (!published) {
                Files.deleteIfExists(temp);
            }
        }
    }
}
