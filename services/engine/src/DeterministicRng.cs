namespace QuantEngine;

/// <summary>
/// Explicit, cross-platform, bit-for-bit deterministic PRNG (Xoshiro256++ seeded via SplitMix64).
/// Never uses System.Random so identical seeds produce identical sequences across .NET versions/OSes.
/// </summary>
public sealed class DeterministicRng
{
    private ulong _s0;
    private ulong _s1;
    private ulong _s2;
    private ulong _s3;

    public DeterministicRng(ulong seed)
    {
        ulong z = seed;
        _s0 = SplitMix64(ref z);
        _s1 = SplitMix64(ref z);
        _s2 = SplitMix64(ref z);
        _s3 = SplitMix64(ref z);
    }

    private static ulong SplitMix64(ref ulong x)
    {
        ulong z = (x += 0x9E3779B97F4A7C15UL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    private static ulong RotateLeft(ulong x, int k) => (x << k) | (x >> (64 - k));

    public ulong NextUInt64()
    {
        ulong result = RotateLeft(_s0 + _s3, 23) + _s0;
        ulong t = _s1 << 17;

        _s2 ^= _s0;
        _s3 ^= _s1;
        _s1 ^= _s2;
        _s0 ^= _s3;

        _s2 ^= t;
        _s3 = RotateLeft(_s3, 45);

        return result;
    }

    /// <summary>
    /// Returns a deterministic integer in [0, maxInclusive] using unbiased rejection sampling.
    /// </summary>
    public long NextInt64Inclusive(long maxInclusive)
    {
        if (maxInclusive <= 0) return 0;
        ulong bound = (ulong)maxInclusive + 1UL;
        ulong threshold = (0UL - bound) % bound;
        while (true)
        {
            ulong r = NextUInt64();
            if (r >= threshold)
            {
                return (long)(r % bound);
            }
        }
    }
}
