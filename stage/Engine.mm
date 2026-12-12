#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
static id<MTLDevice> gpu;
static id<MTLCommandQueue> cq;
static id<MTLComputePipelineState> ps, post;
static id<MTLRenderPipelineState> rp, light;
static id<MTLBuffer> X, out;
static vector<id<MTLBuffer>> V, T;
static vector<int> N;
static id<MTLTexture> z, nor, albedo, depth, emit, type, ldr;
static id<MTLDepthStencilState> dz;
static int w, h, W, H;
static void fail(NSString *s) {
    fprintf(stderr, "%s\n", s.UTF8String);
    exit(1);
}
static id<MTLBuffer> buf(size_t n) {
    auto b = [gpu newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b)
        fail(@"GPU buffer allocation failed");
    return b;
}
static id<MTLTexture> surface(MTLPixelFormat fmt, int w, int h, bool cpu = false,
                              bool write = false) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                width:w
                                                               height:h
                                                            mipmapped:NO];
    d.storageMode = cpu ? MTLStorageModeShared : MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead;
    if (write)
        d.usage |= MTLTextureUsageShaderWrite;
    if (!cpu && !write)
        d.usage |= MTLTextureUsageRenderTarget;
    auto t = [gpu newTextureWithDescriptor:d];
    if (!t)
        fail(@"GPU texture allocation failed");
    return t;
}
extern "C" void start(int width, int ss, void *atlas) {
    @autoreleasepool {
        NSError *err = nil;
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu)
            fail(@"No accessible Metal device.");
        w = width;
        h = width * 3 / 4;
        W = w * ss;
        H = h * ss;
        fprintf(stderr, "%s   %d x %d -> %d x %d\n", gpu.name.UTF8String, W, H, w, h);
        cq = [gpu newCommandQueue];
        NSString *s = [NSString stringWithContentsOfFile:@"stage.metal"
                                                encoding:NSUTF8StringEncoding
                                                   error:&err];
        if (!s)
            fail(err.localizedDescription);
        auto lib = [gpu newLibraryWithSource:s options:nil error:&err];
        if (!lib)
            fail(err.localizedDescription);
        ps = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"resolve"]
                                                error:&err];
        if (!ps)
            fail(err.localizedDescription);
        post = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"film"]
                                                  error:&err];
        if (!post)
            fail(err.localizedDescription);
        for (int i = 0; i < 2; i++) {
            MTLRenderPipelineDescriptor *r = [MTLRenderPipelineDescriptor new];
            r.vertexFunction = [lib newFunctionWithName:i ? @"cast" : @"project"];
            r.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (!i) {
                r.fragmentFunction = [lib newFunctionWithName:@"paint"];
                r.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                r.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            }
            auto res = [gpu newRenderPipelineStateWithDescriptor:r error:&err];
            if (!res)
                fail(err.localizedDescription);
            if (i)
                light = res;
            else
                rp = res;
        }
        MTLDepthStencilDescriptor *ds = [MTLDepthStencilDescriptor new];
        ds.depthWriteEnabled = YES;
        ds.depthCompareFunction = MTLCompareFunctionLess;
        dz = [gpu newDepthStencilStateWithDescriptor:ds];
        X = buf(80 * 32768);
        out = buf(w * h * 4);
        z = surface(MTLPixelFormatDepth32Float, W, H);
        depth = surface(MTLPixelFormatDepth32Float, 2048, 2048);
        nor = surface(MTLPixelFormatRGBA16Float, W, H);
        albedo = surface(MTLPixelFormatRGBA16Float, W, H);
        ldr = surface(MTLPixelFormatRGBA16Float, w, h, false, true);
        emit = surface(MTLPixelFormatRGBA8Unorm, w, h, true);
        type = surface(MTLPixelFormatR8Unorm, 2048, 2048, true);
        [type replaceRegion:MTLRegionMake2D(0, 0, 2048, 2048)
                mipmapLevel:0
                  withBytes:atlas
                bytesPerRow:2048];
    }
}
extern "C" int upload(int nv, int nt, void *v, void *t) {
    @autoreleasepool {
        V.push_back(buf(nv * 48));
        T.push_back(buf(nt * 16));
        N.push_back(nt * 3);
        memcpy(V.back().contents, v, nv * 48);
        memcpy(T.back().contents, t, nt * 16);
        return (int)N.size() - 1;
    }
}
extern "C" void draw(float *cfg, int n, int *cmds, int cnt, void *mat, void *screen, void *rgba) {
    @autoreleasepool {
        if (cnt >= 32768)
            fail(@"Scene exceeds instance pool");
        memcpy(X.contents, mat, cnt * 80);
        if (screen)
            [emit replaceRegion:MTLRegionMake2D(0, 0, w, h)
                    mipmapLevel:0
                      withBytes:screen
                    bytesPerRow:w * 4];
        auto cb = [cq commandBuffer];
        for (int pass = 1; pass >= 0; pass--) {
            MTLRenderPassDescriptor *desc = [MTLRenderPassDescriptor renderPassDescriptor];
            desc.depthAttachment.texture = pass ? depth : z;
            desc.depthAttachment.loadAction = MTLLoadActionClear;
            desc.depthAttachment.storeAction = pass ? MTLStoreActionStore : MTLStoreActionDontCare;
            desc.depthAttachment.clearDepth = 1.;
            if (!pass)
                for (int k = 0; k < 2; k++) {
                    auto a = desc.colorAttachments[k];
                    a.texture = k ? albedo : nor;
                    a.loadAction = MTLLoadActionClear;
                    a.storeAction = MTLStoreActionStore;
                    a.clearColor = MTLClearColorMake(0, 0, 0, 0);
                }
            id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:desc];
            [r setRenderPipelineState:pass ? light : rp];
            [r setDepthStencilState:dz];
            [r setVertexBytes:cfg length:256 atIndex:0];
            [r setVertexBuffer:X offset:0 atIndex:3];
            if (!pass) {
                [r setFragmentBytes:cfg length:256 atIndex:0];
                [r setFragmentTexture:depth atIndex:0];
                [r setFragmentTexture:emit atIndex:1];
                [r setFragmentTexture:type atIndex:2];
            }
            for (int j = 0; j < n; j++) {
                int *c = cmds + 4 * j;
                int i = c[0];
                if (pass && !c[3])
                    continue;
                [r setVertexBuffer:V[i] offset:0 atIndex:1];
                [r setVertexBuffer:T[i] offset:0 atIndex:2];
                [r drawPrimitives:MTLPrimitiveTypeTriangle
                      vertexStart:0
                      vertexCount:N[i]
                    instanceCount:c[2]
                     baseInstance:c[1]];
            }
            [r endEncoding];
        }
        for (int k = 0; k < 2; k++) {
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:k ? post : ps];
            [enc setBytes:cfg length:256 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setTexture:nor atIndex:0];
            [enc setTexture:albedo atIndex:1];
            [enc setTexture:ldr atIndex:2];
            [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error)
            fail(cb.error.localizedDescription);
        memcpy(rgba, out.contents, w * h * 4);
    }
}
extern "C" void refresh(int k, int length, void *p) {
    if (k < 0 || k >= int(V.size()) || length * 48 != V[k].length)
        fail(@"Frame topology changed.");
    memcpy(V[k].contents, p, length * 48);
}

// Resolve nearest available depth in metres from the geometry attachment.
extern "C" void zpass(float *result) {
    @autoreleasepool {
        static id<MTLBuffer> staging = nil;
        if (!staging)
            staging = buf(size_t(W) * H * 8);
        auto cb = [cq commandBuffer];
        auto enc = [cb blitCommandEncoder];
        [enc copyFromTexture:nor
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(W, H, 1)
                            toBuffer:staging
                   destinationOffset:0
              destinationBytesPerRow:W * 8
            destinationBytesPerImage:W * H * 8];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error)
            fail(cb.error.localizedDescription);
        const __fp16 *val = (const __fp16 *)staging.contents;
        int ss = W / w;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float lo = 1e5;
                for (int dy = 0; dy < ss; dy++)
                    for (int dx = 0; dx < ss; dx++) {
                        float raw = val[4 * ((y * ss + dy) * W + x * ss + dx) + 3];
                        if (raw > 0.01f && raw < lo)
                            lo = raw;
                    }
                result[y * w + x] = lo >= 1e5 ? 0 : lo;
            }
    }
}
