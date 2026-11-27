using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using Tedd.FastNoise;

const int width = 512;
const int height = 512;

//Step 0: initial data
var terrain = CreateTerrain(width, height);
terrain.Save("/home/nosecat/study/Diploma/terrain.png");
var rain = CreateRain(width, height);
rain.Save("/home/nosecat/study/Diploma/rain.png");

//Step 1: Run simulation
var (terrainErosion, erosionHeatmap) = HydraulicErosionCPU(terrain, rain);
terrainErosion.Save("/home/nosecat/study/Diploma/terrainErosion.png");
erosionHeatmap.Save("/home/nosecat/study/Diploma/erosionHeatmap.png");

//Step 2: Image edit
var erosionHeatmapTreshold = Threshold(erosionHeatmap, 127);
erosionHeatmapTreshold.Save("/home/nosecat/study/Diploma/erosionHeatmapTreshold.png");
var erosionHeatmapTresholdSkeleton = Skeletonize(erosionHeatmapTreshold);
erosionHeatmapTresholdSkeleton.Save("/home/nosecat/study/Diploma/erosionHeatmapTresholdSkeleton.png");

//Step 3: Extract graph
//

//Step 0:
Image<Rgba32> CreateTerrain(int width, int height)
{
    var image = new Image<Rgba32>(width, height);

    var noise = new NoiseGenerator(seed: 1)
    {
        NoiseType    = NoiseType.OpenSimplex2,
        FractalType  = FractalType.FBm,
        Octaves      = 5,
        Frequency    = 0.005f,
        Lacunarity   = 2.0f,
        Gain         = 0.4f
    };

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            // Tedd.FastNoise provides GetNoise(x, y) for 2D single-point sampling.
            float value = (noise.GetNoise(x, y) + 1f) / 2f;
            byte brightness = (byte)(value * 255);

            image[x, y] = new Rgba32(brightness, brightness, brightness);
        }
    }

    return image;   
}

Image<Rgba32> CreateRain(int width, int height)
{
    var image = new Image<Rgba32>(width, height, new Rgba32(255, 255, 255, 255));
    return image;
}

//Step 1:
(Image<Rgba32> Eroded, Image<Rgba32> HeatMap) HydraulicErosionCPU(
    Image<Rgba32> terrainImage, Image<Rgba32> rainImage)
{
    const int numDroplets = 70000;
    const int maxLifetime = 30;
    const float inertia = 0.02f;
    const float sedimentCapacityFactor = 8f;
    const float minSedimentCapacity = 0.001f;
    const float erodeSpeed = 0.3f;
    const float depositSpeed = 0.3f;
    const float evaporateSpeed = 0.003f;
    const float gravity = 6f;

    int w = terrainImage.Width;
    int h = terrainImage.Height;

    // Extract heightmap as 1-D float array (0..1).
    float[] heights = new float[w * h];
    float[] dropletHeat = new float[w * h];
    float rainSum = 0f;
    for (int y = 0; y < h; y++)
    {
        for (int x = 0; x < w; x++)
        {
            heights[y * w + x] = terrainImage[x, y].R / 255f;
            rainSum += rainImage[x, y].R / 255f;
        }
    }
    if (rainSum <= 0f) rainSum = w * h;

    // Sample helper: bilinear height + gradient.
    (float height, float gradX, float gradY) Sample(int cx, int cy, float fx, float fy)
    {
        int idx = cy * w + cx;
        float hNW = heights[idx];
        float hNE = heights[idx + 1];
        float hSW = heights[idx + w];
        float hSE = heights[idx + w + 1];

        float gx = (hNE - hNW) * (1 - fy) + (hSE - hSW) * fy;
        float gy = (hSW - hNW) * (1 - fx) + (hSE - hNE) * fx;
        float hh = hNW * (1 - fx) * (1 - fy) + hNE * fx * (1 - fy)
                 + hSW * (1 - fx) * fy       + hSE * fx * fy;
        return (hh, gx, gy);
    }

    var rng = new Random(42);

    for (int d = 0; d < numDroplets; d++)
    {
        // Pick a start cell weighted by the rain map.
        float target = (float)rng.NextDouble() * rainSum;
        float acc = 0f;
        int startIdx = 0;
        for (int i = 0; i < heights.Length; i++)
        {
            acc += rainImage[i % w, i / w].R / 255f;
            if (acc >= target) { startIdx = i; break; }
        }

        float posX = startIdx % w;
        float posY = startIdx / w;
        float dirX = 0f, dirY = 0f;
        float speed = 1f;
        float water = 1f;
        float sediment = 0f;

        for (int life = 0; life < maxLifetime; life++)
        {
            int cx = (int)posX;
            int cy = (int)posY;
            if (cx < 0 || cy < 0 || cx >= w - 1 || cy >= h - 1) break;

            float fx = posX - cx;
            float fy = posY - cy;
            var (height, gradX, gradY) = Sample(cx, cy, fx, fy);
            if (float.IsNaN(height) || float.IsNaN(gradX) || float.IsNaN(gradY)) break;

            // Accumulate droplet heat (bilinear splat).
            int hidx = cy * w + cx;
            dropletHeat[hidx]           += (1 - fx) * (1 - fy);
            dropletHeat[hidx + 1]       += fx       * (1 - fy);
            dropletHeat[hidx + w]       += (1 - fx) * fy;
            dropletHeat[hidx + w + 1]   += fx       * fy;

            // Update direction with inertia.
            dirX = dirX * inertia - gradX * (1 - inertia);
            dirY = dirY * inertia - gradY * (1 - inertia);
            float len = MathF.Sqrt(dirX * dirX + dirY * dirY);
            if (len < 1e-6f) break;
            dirX /= len;
            dirY /= len;

            posX += dirX;
            posY += dirY;

            if (posX < 0 || posY < 0 || posX >= w - 1 || posY >= h - 1) break;

            int ncx = (int)posX;
            int ncy = (int)posY;
            var (newHeight, _, _) = Sample(ncx, ncy, posX - ncx, posY - ncy);
            float deltaH = newHeight - height;

            float capacity = MathF.Max(-deltaH * speed * water * sedimentCapacityFactor,
                                       minSedimentCapacity);

            if (sediment > capacity || deltaH > 0)
            {
                float deposit = (deltaH > 0)
                    ? MathF.Min(deltaH, sediment)
                    : (sediment - capacity) * depositSpeed;
                sediment -= deposit;

                int idx = cy * w + cx;
                heights[idx]           += deposit * (1 - fx) * (1 - fy);
                heights[idx + 1]       += deposit * fx       * (1 - fy);
                heights[idx + w]       += deposit * (1 - fx) * fy;
                heights[idx + w + 1]   += deposit * fx       * fy;

                heights[idx]         = Math.Clamp(heights[idx],         0f, 1f);
                heights[idx + 1]     = Math.Clamp(heights[idx + 1],     0f, 1f);
                heights[idx + w]     = Math.Clamp(heights[idx + w],     0f, 1f);
                heights[idx + w + 1] = Math.Clamp(heights[idx + w + 1], 0f, 1f);
            }
            else
            {
                // Erode: simple 3x3 neighbourhood.
                float erode = MathF.Min((capacity - sediment) * erodeSpeed, -deltaH);

                float sumW = 0f;
                float[] ws = new float[9];
                int[] nbrs = new int[9];
                int k = 0;
                for (int oy = -1; oy <= 1; oy++)
                {
                    for (int ox = -1; ox <= 1; ox++)
                    {
                        int nx = cx + ox;
                        int ny = cy + oy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                        float wgt = (ox == 0 && oy == 0) ? 2f : 1f;
                        nbrs[k] = ny * w + nx;
                        ws[k] = wgt;
                        sumW += wgt;
                        k++;
                    }
                }
                for (int i = 0; i < k; i++)
                {
                    float amount = erode * ws[i] / sumW;
                    float taken = MathF.Min(heights[nbrs[i]], amount);
                    if (float.IsNaN(taken)) break;
                    heights[nbrs[i]] -= taken;
                    sediment += taken;
                }
            }
            // Downhill means deltaH < 0, which must *increase* speed.
            float speedSq = speed * speed - deltaH * gravity;
            if (speedSq <= 0f || float.IsNaN(speedSq)) break;
            speed = MathF.Sqrt(speedSq);

            water *= 1 - evaporateSpeed;
        }
    }

    // Write eroded terrain.
    var eroded = new Image<Rgba32>(w, h);
    for (int y = 0; y < h; y++)
    {
        for (int x = 0; x < w; x++)
        {
            float hv = Math.Clamp(heights[y * w + x], 0f, 1f);
            byte b = (byte)(hv * 255);
            eroded[x, y] = new Rgba32(b, b, b);
        }
    }

    // Write droplet heat map (grayscale).
    float maxHeat = 0f;
    for (int i = 0; i < dropletHeat.Length; i++)
        if (dropletHeat[i] > maxHeat) maxHeat = dropletHeat[i];
    if (maxHeat <= 0f) maxHeat = 1f;

    var heatMap = new Image<Rgba32>(w, h);
    for (int y = 0; y < h; y++)
    {
        for (int x = 0; x < w; x++)
        {
            float t = MathF.Sqrt(dropletHeat[y * w + x] / maxHeat);
            byte b = (byte)(Math.Clamp(t, 0f, 1f) * 255);
            heatMap[x, y] = new Rgba32(b, b, b);
        }
    }

    return (eroded, heatMap);
}

//Step 2
Image<Rgba32> Threshold(Image<Rgba32> image, byte threshold)
{
    var binary = new Image<Rgba32>(image.Width, image.Height);
    for (int y = 0; y < image.Height; y++)
    {
        for (int x = 0; x < image.Width; x++)
        {
            byte v = image[x, y].R;
            byte b = v > threshold ? (byte)255 : (byte)0;
            binary[x, y] = new Rgba32(b, b, b);
        }
    }
    return binary;
}

Image<Rgba32> Skeletonize(Image<Rgba32> binary, byte threshold = 127)
{
    int w = binary.Width, h = binary.Height;

    // Foreground = pixels brighter than the threshold.
    bool[] img = new bool[w * h];
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            img[y * w + x] = binary[x, y].R > threshold;

    bool changed;
    do
    {
        bool pass1 = MarkAndRemove(img, w, h, firstPass: true);
        bool pass2 = MarkAndRemove(img, w, h, firstPass: false);
        changed = pass1 || pass2;
    } while (changed);

    var result = new Image<Rgba32>(w, h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            byte v = img[y * w + x] ? (byte)255 : (byte)0;
            result[x, y] = new Rgba32(v, v, v);
        }
    return result;
}

static bool MarkAndRemove(bool[] img, int w, int h, bool firstPass)
{
    var toRemove = new List<int>();

    for (int y = 1; y < h - 1; y++)
    for (int x = 1; x < w - 1; x++)
    {
        int i = y * w + x;
        if (!img[i]) continue;

        bool p2 = img[i - w];
        bool p3 = img[i - w + 1];
        bool p4 = img[i + 1];
        bool p5 = img[i + w + 1];
        bool p6 = img[i + w];
        bool p7 = img[i + w - 1];
        bool p8 = img[i - 1];
        bool p9 = img[i - w - 1];

        int B = (p2?1:0)+(p3?1:0)+(p4?1:0)+(p5?1:0)+(p6?1:0)+(p7?1:0)+(p8?1:0)+(p9?1:0);
        if (B < 2 || B > 6) continue;

        // A(p): number of 0->1 transitions in p2,p3,...,p9,p2.
        Span<bool> seq = stackalloc bool[9] { p2, p3, p4, p5, p6, p7, p8, p9, p2 };
        int A = 0;
        for (int k = 0; k < 8; k++) if (!seq[k] && seq[k + 1]) A++;
        if (A != 1) continue;

        if (firstPass)
        {
            if (p2 && p4 && p6) continue;
            if (p4 && p6 && p8) continue;
        }
        else
        {
            if (p2 && p4 && p8) continue;
            if (p2 && p6 && p8) continue;
        }
        toRemove.Add(i);
    }

    if (toRemove.Count == 0) return false;
    foreach (int i in toRemove) img[i] = false;
    return true;
}