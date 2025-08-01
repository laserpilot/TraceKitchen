# 🎨 Black-on-White Line Art Workflow

## 🚨 **Common Mistake - The "Invert Trap"**

**What Users Think**: *"My image looks fine - black lines on white background. I don't want to 'invert' it."*

**What Happens**: User unchecks "Invert Image" → Tracer sees white background as foreground → Traces the outer border instead of lines → 97% foreground ratio

## ✅ **Correct Workflow for Black Lines on White Background**

### **Step 1: Upload Your Image**
- Black lines on white/transparent background
- Typical examples: Procreate exports, hand-drawn sketches, line art

### **Step 2: ✅ CHECK "Invert Image"** 
- **Label**: "✅ Invert Image (for black lines on white)"
- **This is REQUIRED** for black-on-white artwork
- The checkbox should be **ENABLED** (checked)

### **Step 3: Verify Preprocessing Preview**
Look for this in the **Preprocessing Preview**:
- **✅ CORRECT**: White lines on BLACK background
- **❌ WRONG**: Black lines on white background
- **✅ CORRECT**: ~3-15% foreground pixels
- **❌ WRONG**: >50% foreground pixels

### **Step 4: Watch for UI Feedback**
The interface now provides clear guidance:
- **🎉 Green message**: "✅ X% foreground - Good ratio for line art!"
- **❌ Red message**: "This will trace the BACKGROUND, not your lines!"
- **🔧 Fix message**: "Enable 'Invert Image' to make lines white on black background"

## 🎯 **Why This Works**

### **Tracing Algorithms Expect**:
- **Foreground** (white pixels) = lines to trace
- **Background** (black pixels) = areas to ignore

### **Your Original Image Has**:
- **Lines** (black pixels) = what you want traced
- **Background** (white pixels) = what you want ignored

### **"Invert Image" Converts**:
- Your black lines → White foreground (traceable)
- Your white background → Black background (ignored)

## 🔧 **Troubleshooting**

### **Problem**: Getting 1-2 paths tracing the border
- **Cause**: "Invert Image" is unchecked
- **Fix**: Check "Invert Image" checkbox

### **Problem**: 97% foreground pixels
- **Cause**: Tracing the white background instead of black lines
- **Fix**: Check "Invert Image" checkbox

### **Problem**: Preview shows black lines on white
- **Cause**: "Invert Image" is unchecked
- **Fix**: Check "Invert Image" - preview should show white lines on black

### **Problem**: No paths generated
- **Cause**: May need threshold adjustment after inversion
- **Fix**: Try threshold values 100-150

## 💡 **Quick Check**

**Before tracing, verify**:
1. ✅ "Invert Image" is CHECKED
2. ✅ Preview shows WHITE lines on BLACK background  
3. ✅ Foreground pixels are 3-15% (not 90%+)
4. ✅ UI shows green success message

**If any of these are wrong**, you'll trace the background instead of your lines!

## 🎨 **Expected Results**

With correct settings, you should see:
- **Hundreds of traced paths** (not just 1-2)
- **3-15% foreground** (reasonable line density)
- **Quality grade A or B** (line art scores well)
- **Good connectivity** (continuous line traces)

The Enhanced Centerline engine with multi-threshold optimization will automatically find the best settings for your artwork! 🚀