package org.note20.yolo;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.view.View;
import java.util.Locale;

// Same dimensions and center as the camera surface. The native detector returns
// upright, unpadded source pixels, so no crop or letterbox offset is applied here.
final class Boxes extends View {
    interface CommitListener { void committed(long sequence, long arrivalNs); }
    private static final int[] COLORS = {0xff78e8c5, 0xff79cfff, 0xffffcb85, 0xffe5a6ff};
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final String[] labels;
    private final float density;
    private float[] rows = new float[0];
    private int width = 1, height = 1;
    private long sequence, arrivalNs, scheduled;

    Boxes(Context context, String[] labels, CommitListener listener) {
        super(context);
        this.labels = labels;
        density = getResources().getDisplayMetrics().density;
        paint.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        getViewTreeObserver().addOnPreDrawListener(() -> {
            if (sequence > scheduled && isShown()) {
                final long current = sequence;
                final long arrival = arrivalNs;
                scheduled = current;
                getViewTreeObserver().registerFrameCommitCallback(() -> listener.committed(current, arrival));
            }
            return true;
        });
    }

    void display(float[] values, int width, int height, long frame, long arrival) {
        rows = values;
        this.width = width;
        this.height = height;
        sequence = frame;
        arrivalNs = arrival;
        invalidate();
    }

    void clear() {
        rows = new float[0];
        scheduled = sequence;
        invalidate();
    }

    @Override protected void onDraw(Canvas canvas) {
        final float sx = (float)getWidth()/width, sy = (float)getHeight()/height;
        for (int i = 0; i + 5 < rows.length; i += 6) {
            int cls = (int) rows[i+5];
            if (cls < 0 || cls >= labels.length) continue;
            float x = Math.max(0, rows[i]*sx), y = Math.max(0, rows[i+1]*sy);
            int color = COLORS[cls % COLORS.length];
            paint.setColor(color);
            paint.setStyle(Paint.Style.STROKE);
            paint.setStrokeWidth(2*density);
            canvas.drawRect(x,y,Math.min(getWidth(),rows[i+2]*sx),Math.min(getHeight(),rows[i+3]*sy),paint);
            String label = String.format(Locale.US,"%s %.0f%%",labels[cls],rows[i+4]*100);
            paint.setStyle(Paint.Style.FILL);
            paint.setTextSize(13*density);
            float tw = paint.measureText(label) + 10*density;
            float left = Math.max(0,Math.min(x,getWidth()-tw));
            float top = Math.max(0,y-22*density);
            canvas.drawRect(left,top,left+tw,top+22*density,paint);
            paint.setColor(Color.rgb(13,24,26));
            canvas.drawText(label,left+5*density,top+16*density,paint);
        }
    }
}
