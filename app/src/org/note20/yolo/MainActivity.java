package org.note20.yolo;

import android.Manifest;
import android.app.Activity;
import android.graphics.Bitmap;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.hardware.Camera;
import android.hardware.display.DisplayManager;
import android.content.res.Configuration;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.provider.Settings;
import android.util.Log;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;
import android.widget.ImageView;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;

@SuppressWarnings("deprecation")
public final class MainActivity extends Activity implements SurfaceHolder.Callback, DisplayManager.DisplayListener {
    private static final String TAG = "Note20YOLO";
    private final Handler main = new Handler(android.os.Looper.getMainLooper());
    // Qualcomm permits one DSP session per app process. Android can overlap
    // Activity instances during recreation, so the queue and handle share its lifetime.
    private static final Handler inference = startInferenceThread();
    private static long engine;
    private static Object activeToken; // Read and written only on the inference queue.
    private Object sessionToken;
    private static Handler startInferenceThread() {
        HandlerThread thread = new HandlerThread("YOLO inference");
        thread.start();
        return new Handler(thread.getLooper());
    }
    private FrameLayout root, viewport;
    private SurfaceView preview;
    private ImageView fixtureImage;
    private Boxes boxes;
    private TextView status;
    private boolean resumed, surfaceReady, engineReady, fixtureMode, permissionRequested;
    private volatile int generation;
    private int frameWidth, frameHeight, rotation, sensorDegrees, displayDegrees=-1;
    private DisplayManager displays;
    private Camera camera;
    private boolean busy;
    private byte[] latest;
    private long latestArrival, sequence, lastDisplayed, firstSequence;
    private long windowStart, offered, inferred, displayed, inferenceNs, ageNs;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN |
                View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);
        displays = getSystemService(DisplayManager.class);
        fixtureMode = getIntent().getBooleanExtra("selftest", false);
        root = new FrameLayout(this);
        root.setBackgroundColor(Color.rgb(9,14,17));
        viewport = new FrameLayout(this);
        root.addView(viewport, new FrameLayout.LayoutParams(-1,-1,Gravity.CENTER));
        preview = new SurfaceView(this);
        viewport.addView(preview);
        preview.getHolder().addCallback(this);
        if (fixtureMode) {
            preview.setVisibility(View.GONE);
            fixtureImage = new ImageView(this);
            fixtureImage.setScaleType(ImageView.ScaleType.FIT_XY);
            viewport.addView(fixtureImage);
            frameWidth=768; frameHeight=576;
        }
        try {
            String[] labels = new String(readAsset("classes.txt"), StandardCharsets.UTF_8).trim().split("\n");
            boxes = new Boxes(this, labels, this::onFrameCommitted);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot load labels",e);
        }
        viewport.addView(boxes);
        status = new TextView(this);
        status.setTextColor(0xffd5ffed);
        status.setTextSize(14);
        status.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        status.setPadding(dp(13),dp(8),dp(13),dp(8));
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(0xdb142323);
        bg.setCornerRadius(dp(9));
        status.setBackground(bg);
        FrameLayout.LayoutParams label = new FrameLayout.LayoutParams(-2,-2,Gravity.TOP | Gravity.LEFT);
        label.setMargins(dp(12),dp(10),dp(12),0);
        root.addView(status, label);
        root.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or_,ob) -> fitPreview());
        setContentView(root);

    }

    private int dp(float value) { return Math.round(getResources().getDisplayMetrics().density * value); }
    private byte[] readAsset(String name) throws IOException {
        try (InputStream in=getAssets().open(name); ByteArrayOutputStream out=new ByteArrayOutputStream()) {
            byte[] data = new byte[16384];
            int n;
            while ((n=in.read(data))!=-1) out.write(data,0,n);
            return out.toByteArray();
        }
    }

    @Override protected void onResume() {
        super.onResume();
        resumed = true;
        displays.registerDisplayListener(this,main);
        int session = ++generation;
        Object token = new Object();
        sessionToken = token;
        status.setOnClickListener(null);
        status.setText("DSP 모델 준비 중");
        inference.post(() -> initialize(session,token));
        if (!fixtureMode && checkSelfPermission(Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED
                && !permissionRequested) {
            permissionRequested = true;
            requestPermissions(new String[]{Manifest.permission.CAMERA},1);
        }
    }

    private void initialize(int session,Object token) {
        if (session!=generation) return;
        try {
            boolean created = engine==0;
            if (created) {
                File dlc = new File(getCodeCacheDir(),"detector.dlc");
                try (InputStream in=getAssets().open("detector.dlc"); FileOutputStream out=new FileOutputStream(dlc)) {
                    byte[] chunk=new byte[65536];
                    int n;
                    while ((n=in.read(chunk))!=-1) out.write(chunk,0,n);
                }
                engine = NativeDetector.open(dlc.getAbsolutePath(),getApplicationInfo().nativeLibraryDir);
                if (engine==0) throw new IllegalStateException("Empty detector handle");
            }
            NativeDetector.setActive(engine,true);
            activeToken = token;
            Log.i(TAG,"ENGINE_READY backend=DSP created="+created);
            if (session!=generation) return;
            if (fixtureMode) {
                byte[] bgr = readAsset("dog.bgr");
                float[] result = NativeDetector.fixture(engine,bgr,768,576);
                if (session!=generation) return;
                int[] colors = new int[768*576];
                for (int i=0;i<colors.length;i++)
                    colors[i] = Color.rgb(bgr[3*i+2]&255,bgr[3*i+1]&255,bgr[3*i]&255);
                Bitmap bitmap = Bitmap.createBitmap(colors,768,576,Bitmap.Config.ARGB_8888);
                for (int i=0;i<result.length;i+=6)
                    Log.i(TAG,String.format(Locale.US,"FIXTURE class_id=%d score=%.7f box=%.4f,%.4f,%.4f,%.4f",
                            (int)result[i+5],result[i+4],result[i],result[i+1],result[i+2],result[i+3]));
                Log.i(TAG,"FIXTURE_DONE count="+result.length/6);
                main.post(() -> {
                    if (session!=generation) return;
                    fitPreview();
                    fixtureImage.setImageBitmap(bitmap);
                    boxes.display(result,768,576,++sequence,SystemClock.elapsedRealtimeNanos());
                    status.setText("DSP 샘플 검출  ·  "+(result.length/6)+"개");
                });
            } else {
                main.post(() -> { if (session==generation) { engineReady=true; startCameraIfReady(); } });
            }
        } catch (Exception | LinkageError e) {
            Log.e(TAG,"ENGINE_ERROR",e);
            main.post(() -> { if (session==generation) status.setText("DSP 초기화 실패  ·  "+e.getMessage()); });
        }
    }

    @Override public void onRequestPermissionsResult(int code,String[] names,int[] grant) {
        super.onRequestPermissionsResult(code,names,grant);
        if (code==1) startCameraIfReady();
    }

    private void startCameraIfReady() {
        if (!resumed || !surfaceReady || !engineReady || fixtureMode || camera!=null) return;
        if (checkSelfPermission(Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED) {
            status.setText("카메라 권한 허용  ›");
            status.setOnClickListener(v -> startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.fromParts("package",getPackageName(),null))));
            return;
        }
        status.setOnClickListener(null);
        try {
            Camera.CameraInfo info = new Camera.CameraInfo();
            int id=0;
            for (;id<Camera.getNumberOfCameras();id++) {
                Camera.getCameraInfo(id,info);
                if (info.facing==Camera.CameraInfo.CAMERA_FACING_BACK) break;
            }
            if (id==Camera.getNumberOfCameras()) throw new IllegalStateException("후면 카메라 없음");
            camera = Camera.open(id);
            Camera.Parameters p = camera.getParameters();
            Camera.Size chosen = chooseSize(p.getSupportedPreviewSizes());
            frameWidth = chosen.width; frameHeight = chosen.height;
            p.setPreviewSize(frameWidth,frameHeight);
            p.setPreviewFormat(ImageFormat.NV21);
            int[] range = chooseFps(p.getSupportedPreviewFpsRange());
            p.setPreviewFpsRange(range[0],range[1]);
            if (p.getSupportedFocusModes().contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO))
                p.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);
            camera.setParameters(p);
            sensorDegrees=info.orientation; displayDegrees=-1;
            updateOrientation();
            camera.setPreviewDisplay(preview.getHolder());
            camera.setPreviewCallbackWithBuffer(this::onFrame);
            for (int i=0;i<4;i++) camera.addCallbackBuffer(new byte[frameWidth*frameHeight*3/2]);
            busy=false; firstSequence=sequence+1;
            resetWindow();
            status.setText("DSP  ·  검출 시작");
            camera.startPreview();
            main.postDelayed(statTick,5000);
            Log.i(TAG,String.format(Locale.US,"CAMERA id=%d width=%d height=%d rotation=%d fps_range=%d,%d",
                    id,frameWidth,frameHeight,rotation,range[0],range[1]));
        } catch (Exception e) {
            Log.e(TAG,"CAMERA_ERROR",e);
            stopCamera();
            status.setText("카메라 연결 실패  ·  다시 시도");
            status.setOnClickListener(v -> startCameraIfReady());
        }
    }

    private static Camera.Size chooseSize(List<Camera.Size> sizes) {
        Camera.Size best = sizes.get(0);
        int distance = Integer.MAX_VALUE;
        for (Camera.Size s : sizes) {
            int d=Math.abs(s.width-640)+Math.abs(s.height-480);
            if (d<distance) { best=s; distance=d; }
        }
        return best;
    }
    private static int[] chooseFps(List<int[]> ranges) {
        int[] best=ranges.get(0);
        int penalty=Integer.MAX_VALUE;
        for (int[] range:ranges) {
            int d=2*Math.abs(range[1]-30000)+Math.abs(range[0]-30000);
            if (d<penalty) { best=range; penalty=d; }
        }
        return best;
    }
    private void updateOrientation() {
        if (camera==null) return;
        int current=getWindowManager().getDefaultDisplay().getRotation()*90;
        if (current==displayDegrees) return;
        displayDegrees=current;
        rotation=(sensorDegrees-displayDegrees+360)%360;
        camera.setDisplayOrientation(rotation);
        boxes.clear();
        fitPreview();
        Log.i(TAG,String.format(Locale.US,"GEOMETRY sensor=%d display=%d rotation=%d upright=%dx%d",
                sensorDegrees,displayDegrees,rotation,uprightWidth(),uprightHeight()));
    }
    @Override public void onDisplayAdded(int id) {}
    @Override public void onDisplayRemoved(int id) {}
    @Override public void onDisplayChanged(int id) { updateOrientation(); }
    @Override public void onConfigurationChanged(Configuration config) {
        super.onConfigurationChanged(config);
        main.post(this::updateOrientation);
    }

    private int uprightWidth() { return rotation%180==0 ? frameWidth : frameHeight; }
    private int uprightHeight() { return rotation%180==0 ? frameHeight : frameWidth; }
    private void fitPreview() {
        if (frameWidth==0 || root.getWidth()==0) return;
        double scale=Math.min((double)root.getWidth()/uprightWidth(),(double)root.getHeight()/uprightHeight());
        int w=(int)Math.round(uprightWidth()*scale), h=(int)Math.round(uprightHeight()*scale);
        FrameLayout.LayoutParams lp=(FrameLayout.LayoutParams)viewport.getLayoutParams();
        if (w!=lp.width || h!=lp.height) { lp.width=w; lp.height=h; viewport.setLayoutParams(lp); }
    }

    private void onFrame(byte[] data,Camera source) {
        if (source!=camera || data==null) return;
        offered++;
        if (latest!=null) camera.addCallbackBuffer(latest);
        latest=data; latestArrival=SystemClock.elapsedRealtimeNanos();
        if (!busy) processLatest();
    }
    private void processLatest() {
        if (latest==null || camera==null) return;
        final Camera owner=camera;
        final byte[] frame=latest;
        final long arrival=latestArrival;
        final int w=frameWidth, h=frameHeight, angle=rotation;
        busy=true; latest=null;
        inference.post(() -> {
            try {
                long start=SystemClock.elapsedRealtimeNanos();
                float[] result=NativeDetector.nv21(engine,frame,w,h,angle);
                long elapsed=SystemClock.elapsedRealtimeNanos()-start;
                main.post(() -> {
                    if (camera!=owner) return;
                    camera.addCallbackBuffer(frame);
                    inferred++; inferenceNs+=elapsed;
                    if (angle==rotation) boxes.display(result,uprightWidth(),uprightHeight(),++sequence,arrival);
                    busy=false; processLatest();
                });
            } catch (Exception | LinkageError e) {
                Log.e(TAG,"DETECTION_ERROR",e);
                main.post(() -> { if (camera==owner) { stopCamera(); status.setText("DSP 검출 실패  ·  "+e.getMessage()); } });
            }
        });
    }
    private void onFrameCommitted(long frame,long arrival) {
        if (camera==null || frame<firstSequence || frame<=lastDisplayed) return;
        lastDisplayed=frame; displayed++;
        ageNs+=SystemClock.elapsedRealtimeNanos()-arrival;
    }
    private void resetWindow() {
        windowStart=SystemClock.elapsedRealtimeNanos();
        offered=0; inferred=0; displayed=0; inferenceNs=0; ageNs=0;
    }
    private final Runnable statTick = new Runnable() {
        @Override public void run() {
            if (camera==null) return;
            double seconds=(SystemClock.elapsedRealtimeNanos()-windowStart)/1e9;
            double fps=displayed/seconds;
            double ms=inferred==0?0:inferenceNs*1e-6/inferred;
            double age=displayed==0?0:ageNs*1e-6/displayed;
            Log.i(TAG,String.format(Locale.US,"STATS seconds=%.3f offered=%d inferred=%d displayed=%d fps=%.2f mean_infer_ms=%.2f mean_age_ms=%.2f",
                    seconds,offered,inferred,displayed,fps,ms,age));
            status.setText(String.format(Locale.US,"DSP  ·  %.1f FPS  ·  %.0f ms",fps,ms));
            resetWindow(); main.postDelayed(this,5000);
        }
    };
    private void stopCamera() {
        main.removeCallbacks(statTick);
        Camera old=camera; camera=null; latest=null; busy=false;
        boxes.clear();
        if (old!=null) {
            old.setPreviewCallbackWithBuffer(null);
            old.stopPreview(); old.release();
        }
    }
    @Override public void surfaceCreated(SurfaceHolder holder) { surfaceReady=true; startCameraIfReady(); }
    @Override public void surfaceChanged(SurfaceHolder holder,int fmt,int w,int h) { updateOrientation(); }
    @Override public void surfaceDestroyed(SurfaceHolder holder) { surfaceReady=false; stopCamera(); }
    @Override protected void onPause() {
        resumed=false; generation++; engineReady=false;
        displays.unregisterDisplayListener(this);
        stopCamera();
        Object token=sessionToken;
        sessionToken=null;
        inference.post(() -> {
            if (engine!=0 && activeToken==token) {
                NativeDetector.setActive(engine,false);
                activeToken=null;
            }
        });
        super.onPause();
    }
}
