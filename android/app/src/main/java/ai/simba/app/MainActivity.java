package ai.simba.app;

import ai.simba.NativeRuntime;
import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Minimal offline-first UI for loading a SIMBA model and running native inference. */
public final class MainActivity extends Activity {
    private static final int PICK_MODEL = 41;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private NativeRuntime runtime;
    private TextView status;
    private EditText prompt;
    private EditText output;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(20, 20, 20, 20);

        TextView heading = new TextView(this);
        heading.setText("SIMBA · Local AI");
        heading.setTextSize(24);
        root.addView(heading);

        status = new TextView(this);
        status.setText("Choose a compatible .simba model to begin.");
        root.addView(status);

        Button choose = new Button(this);
        choose.setText("Choose model");
        choose.setOnClickListener(view -> chooseModel());
        root.addView(choose);

        prompt = new EditText(this);
        prompt.setHint("Ask SIMBA something");
        prompt.setMinLines(2);
        root.addView(prompt, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        Button run = new Button(this);
        run.setText("Generate");
        run.setOnClickListener(view -> generate());
        root.addView(run);

        output = new EditText(this);
        output.setHint("Response");
        output.setMinLines(8);
        output.setGravity(android.view.Gravity.TOP);
        output.setFocusable(false);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(output);
        root.addView(scroll, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        setContentView(root);
    }

    private void chooseModel() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.setType("*/*");
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        startActivityForResult(intent, PICK_MODEL);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != PICK_MODEL || resultCode != RESULT_OK || data == null) return;
        Uri uri = data.getData();
        if (uri == null) return;
        status.setText("Copying model into app-private storage…");
        worker.execute(() -> {
            try {
                File modelDir = new File(getFilesDir(), "models");
                if (!modelDir.exists() && !modelDir.mkdirs()) {
                    throw new IllegalStateException("Could not create model directory");
                }
                File model = new File(modelDir, "selected.simba");
                try (InputStream in = getContentResolver().openInputStream(uri);
                     FileOutputStream out = new FileOutputStream(model)) {
                    if (in == null) throw new IllegalStateException("Could not open selected model");
                    byte[] buffer = new byte[64 * 1024];
                    int count;
                    while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
                    out.getFD().sync();
                }
                NativeRuntime loaded = new NativeRuntime(model.getAbsolutePath());
                runOnUiThread(() -> {
                    NativeRuntime previous = runtime;
                    runtime = loaded;
                    if (previous != null) previous.close();
                    status.setText("Model loaded · local native inference ready");
                });
            } catch (Exception error) {
                runOnUiThread(() -> status.setText("Model load failed: " + error.getMessage()));
            }
        });
    }

    private void generate() {
        String question = prompt.getText().toString().trim();
        if (question.isEmpty()) {
            status.setText("Enter a prompt first.");
            return;
        }
        if (runtime == null) {
            status.setText("Choose a model first.");
            return;
        }
        NativeRuntime selected = runtime;
        status.setText("Generating locally…");
        worker.execute(() -> {
            try {
                String answer = selected.generate(question, 256);
                runOnUiThread(() -> {
                    output.setText(answer);
                    status.setText("Ready · inference ran locally");
                });
            } catch (Exception error) {
                runOnUiThread(() -> status.setText("Generation failed: " + error.getMessage()));
            }
        });
    }

    @Override
    protected void onDestroy() {
        worker.shutdownNow();
        if (runtime != null) runtime.close();
        super.onDestroy();
    }
}
