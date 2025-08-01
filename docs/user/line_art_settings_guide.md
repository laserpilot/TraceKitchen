# 🎨 Line Art Settings Guide for OptiTrace

## 📁 **File Type: Black Lines on Transparent Background**
*Like your `pathtree_drawing.png`*

### ✅ **Recommended Settings:**

#### **Basic Settings (Simple Mode):**
- **Invert Image**: ❌ **DISABLE** (most important!)
- **Binary Threshold**: 127 (or try 100-150)

#### **Advanced Settings (Enhanced Centerline):**
- **Multi-threshold Optimization**: ✅ Enable
- **Threshold Range**: 80-180 (narrower range for clean line art)
- **Auto Contrast**: ✅ Enable 
- **Equalize Illumination**: ❌ Disable (not needed for clean drawings)
- **Median Filter**: ❌ Disable (might blur thin lines)

### 🔍 **Why These Settings?**

1. **Invert = OFF**: Your black lines should stay black (foreground)
2. **Threshold ~127**: Clean separation between black lines and white background
3. **Multi-threshold**: Finds optimal threshold automatically
4. **No median filter**: Preserves thin line details

### 🧪 **Testing Process:**

1. **Upload your image**
2. **Check preprocessing preview** - you should see:
   - Black lines on white background
   - Clean, sharp edges
   - No inverted colors
3. **Foreground pixel %** should be 5-20% for typical line art
4. **If preview looks wrong:**
   - Toggle "Invert Image" 
   - Adjust threshold
   - Check "Enlarge Preview" for details

### 🚨 **Common Issues & Fixes:**

#### **Preview shows white lines on black background:**
- ❌ Problem: "Invert Image" is enabled
- ✅ Fix: Disable "Invert Image"

#### **Lines are too thick/thin in preview:**
- ❌ Problem: Threshold too low/high
- ✅ Fix: Adjust threshold (try 100, 127, 150)

#### **Lines are broken/fragmented:**  
- ❌ Problem: Threshold cutting through gray anti-aliasing
- ✅ Fix: Lower threshold to capture gray pixels

#### **Too much noise/artifacts:**
- ❌ Problem: Threshold too low, capturing gray pixels
- ✅ Fix: Raise threshold to 150+

### 📊 **Expected Results for Line Art:**

- **Foreground pixels**: 5-20% (mostly white background)
- **Path count**: 10-50 (depends on complexity)
- **Quality grade**: A or B (line art should score high)
- **Connectivity**: High (continuous lines preferred)

### 💡 **Pro Tips:**

1. **Start with Enhanced Centerline engine** - it's optimized for your use case
2. **Enable multi-threshold** - it will test 8 different values automatically  
3. **Watch the preprocessing stats** - if foreground % is >50%, something's wrong
4. **Use "Enlarge Preview"** to inspect details before tracing
5. **Quality recommendations** will guide you to better settings

### 🎯 **Quick Setup for Your File:**

```
Engine: Enhanced Centerline
Mode: Advanced
Invert Image: ❌ OFF
Multi-threshold: ✅ ON  
Threshold Range: 80-180
Auto Contrast: ✅ ON
Median Filter: ❌ OFF
```

This should give you clean, continuous centerline traces perfect for pen plotting! 🖊️