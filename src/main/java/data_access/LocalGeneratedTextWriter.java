package data_access;

import use_case.export_text.ExportDestination;
import use_case.export_text.GeneratedTextWriter;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.LinkOption;
import java.nio.file.StandardCopyOption;

/** Writes generated text to a local file. */
public final class LocalGeneratedTextWriter implements GeneratedTextWriter {
    @FunctionalInterface
    interface ContentWriter {
        void write(Path stagingFile, String text) throws IOException;
    }

    private final ContentWriter writeContents;

    public LocalGeneratedTextWriter() {
        this((path, text) -> Files.writeString(path, text, StandardCharsets.UTF_8));
    }

    LocalGeneratedTextWriter(ContentWriter writeContents) {
        this.writeContents = writeContents;
    }

    @Override
    public void write(ExportDestination destination, String displayedText) throws IOException {
        Path target = destination.path().toAbsolutePath();
        if (target.getParent() == null) {
            throw new IOException("Choose a file for the export.");
        }
        if (destination.overwriteApproved() && Files.exists(target, LinkOption.NOFOLLOW_LINKS)) {
            target = target.toRealPath();
            if (!Files.isRegularFile(target) || !Files.isWritable(target)) {
                throw new IOException("Choose a writable file for the export: " + target);
            }
        }

        Path temp = Files.createTempFile(target.getParent(), ".generated-text-", ".tmp");
        boolean moved = false;
        try {
            writeContents.write(temp, displayedText);
            if (destination.overwriteApproved()) {
                Files.move(temp, target, StandardCopyOption.ATOMIC_MOVE);
                moved = true;
            } else {
                try {
                    Files.createLink(target, temp);
                } catch (UnsupportedOperationException unsupported) {
                    throw new IOException("This folder cannot publish a new export safely. Choose another folder.",
                            unsupported);
                }
            }
        } finally {
            if (!moved) {
                Files.deleteIfExists(temp);
            }
        }
    }
}
