#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
static NSWindow *viewport;
static NSView *panel;
static CGColorSpaceRef color;
static bool stopped = false;
static int action = 0;
static float yaw = 0, prev = 0;
@interface StagePanel : NSView <NSWindowDelegate>
@end
@implementation StagePanel
- (BOOL)isFlipped {
    return YES;
}
- (BOOL)acceptsFirstResponder {
    return YES;
}
- (void)keyDown:(NSEvent *)e {
    NSString *s = e.charactersIgnoringModifiers.lowercaseString;
    if (s.length)
        action = [s characterAtIndex:0];
}
- (void)mouseDown:(NSEvent *)e {
    prev = e.locationInWindow.x;
}
- (void)mouseDragged:(NSEvent *)e {
    float x = e.locationInWindow.x;
    yaw += (x - prev) * .005;
    prev = x;
}
- (void)scrollWheel:(NSEvent *)e {
    yaw += e.scrollingDeltaY * .004;
}
- (void)windowWillClose:(NSNotification *)note {
    stopped = true;
}
@end
extern "C" void open_stage(int w, int h) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        [NSApp finishLaunching];
        NSRect max = [NSScreen mainScreen].visibleFrame;
        double s = MIN(1., (max.size.height - 88.) / h);
        NSRect r = NSMakeRect(0, 0, w * s, h * s);
        viewport = [[NSWindow alloc]
            initWithContentRect:r
                      styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskResizable |
                                NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
                        backing:NSBackingStoreBuffered
                          defer:NO];
        viewport.title = @"1984    /    Metal viewport";
        viewport.releasedWhenClosed = NO;
        viewport.contentAspectRatio = r.size;
        StagePanel *v = [[StagePanel alloc] initWithFrame:r];
        panel = v;
        v.wantsLayer = YES;
        v.layer.contentsGravity = kCAGravityResizeAspect;
        v.layer.backgroundColor = NSColor.blackColor.CGColor;
        viewport.contentView = v;
        viewport.delegate = v;
        [viewport center];
        [viewport makeKeyAndOrderFront:nil];
        [viewport makeFirstResponder:v];
        [NSApp activateIgnoringOtherApps:YES];
        color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    }
}
extern "C" int events(float *shift) {
    @autoreleasepool {
        NSEvent *e;
        while ((e = [NSApp nextEventMatchingMask:NSEventMaskAny
                                       untilDate:NSDate.distantPast
                                          inMode:NSDefaultRunLoopMode
                                         dequeue:YES])) {
            if ((e.modifierFlags & NSEventModifierFlagCommand) && e.type == NSEventTypeKeyDown &&
                [e.charactersIgnoringModifiers isEqual:@"q"]) {
                stopped = true;
                break;
            }
            [NSApp sendEvent:e];
        }
        [NSApp updateWindows];
        int result = action;
        action = 0;
        *shift = yaw;
        yaw = 0;
        return stopped ? -1 : result;
    }
}
extern "C" void show_stage(int w, int h, void *data) {
    @autoreleasepool {
        CFDataRef pixels = CFDataCreate(NULL, (const UInt8 *)data, w * h * 4);
        CGDataProviderRef provider = CGDataProviderCreateWithCFData(pixels);
        CGImageRef img = CGImageCreate(w, h, 8, 32, 4 * w, color,
                                       kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big,
                                       provider, NULL, false, kCGRenderingIntentDefault);
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        panel.layer.contents = (__bridge id)img;
        [CATransaction commit];
        [CATransaction flush];
        CGImageRelease(img);
        CGDataProviderRelease(provider);
        CFRelease(pixels);
    }
}
