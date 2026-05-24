/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#include "Utils/Math/MathConstants.slangh"
import Scene.Scene;
import Utils.Color.ColorHelpers;
import Utils.Debug.PixelDebug;
import PackedTypes;
import Scene.RaytracingInline;

// Set default value for RTXDI_INSTALLED.
// We want this shader module to compile even if no external defines are set.
#ifndef RTXDI_INSTALLED
#define RTXDI_INSTALLED 0
#endif

#ifndef RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
#define RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS 0
#endif

#if RTXDI_INSTALLED

// Thread groups size for launches. Not user controllable, due to internal RTXDI restrictions
static const uint kRTXDIGroupSize = 16;

#if RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
/** Per-pixel analysis record for spatial reuse replacements.
*/
struct RTXDI_PointwiseLogDensityKLRecord
{
    uint4 pixel_and_neighbour;         ///< pixel.xy, replacement neighbour.xy.
    uint4 frame_iteration_and_counts;  ///< frame index, spatial iteration, replacement count, valid flag.
    uint4 light_and_m;                 ///< center light index, incoming light index, center M, incoming M.
    float4 metrics;                    ///< Pointwise log-density KL, incoming current PDF, incoming neighbour PDF, center PDF.
    float4 light_data;                 ///< center luminance, incoming current luminance, incoming neighbour luminance, incoming invPdf.
    float4 sample_uv;                  ///< center UV, incoming UV.
};
#endif

/** Global data structure used to hold parameters and resources for RTXDI.
*/
struct RTXDI
{
    RTXDI_ResamplingRuntimeParameters params;           ///< RTXDI runtime parameters (potentially changing every frame).

    uint    frameIndex;                                 ///< Current frame index. Used to make sure we use different random numbers each frame.
    uint2   frameDim;                                   ///< Frame dimensions in pixels.
    uint    pixelCount;                                 ///< Equivalent to frameDim.x * frameDim.y.
    float   rayEpsilon;                                 ///< Our ray-epsilon.
    uint    currentSurfaceBufferIndex;                  ///< Index of the surface data buffer for the current frame (0 or 1)
    uint    prevSurfaceBufferIndex;                     ///< Index of the surface data buffer for the previous frame (0 or 1).

    // Camera data for the previous frame.
    float3  prevCameraU;
    float3  prevCameraV;
    float3  prevCameraW;
    float2  prevCameraJitter;

    bool    storeCompactLightInfo;                      ///< Enable storing compact light info for presampled light tiles.
    bool    useEmissiveTextures;                        ///< Lookup final triangle emission in emissive texture.

    // Parameters to control how RTXDI generates initial light candidate samples.
    uint    localLightCandidateCount;                   ///< Number of initial candidates (per pixel) on local lights.
    uint    infiniteLightCandidateCount;                ///< Number of initial candidates (per pixel) on infinite lights.
    uint    envLightCandidateCount;                     ///< Number of initial candidates (per pixel) on the environment light.
    uint    brdfCandidateCount;                         ///< Number of initial candidates (per pixel) from brdf.
    float   brdfCutoff;                                 ///< Value in range[0, 1] to determine how much to shorten BRDF rays. 0 to disable shortening.

    // Parameters needed to control RTXDI sample reuse (generally).
    uint    maxHistoryLength;                           ///< Maximum history length for temporal reuse, measured in frames.
    uint    biasCorrectionMode;                         ///< See definition of BiasCorrection in RTXDI.h.
    float   depthThreshold;                             ///< Relative depth difference at which pixels are classified too far apart to be reused (0.1 = 10%).
    float   normalThreshold;                            ///< Cosine of the angle between normals, below which pixels are classified too far apart to be reused.

    // Parameters needed to control RTXDI's spatial reuse (and spatiotemporal reuse).
    float   samplingRadius;                             ///< Screen-space radius for spatial resampling, measured in pixels.
    uint    spatialSampleCount;                         ///< Number of neighbor pixels considered for resampling.
    uint    disocclusionSampleCount;                    ///< Number of neighbor pixels considered for resampling in disoccluded regions.

    // Parameters needed to control RTXDI's temporal reuse (and spatiotemporal reuse).
    float   boilingFilterStrength;                      ///< 0 = off, 1 = full strength.
    bool    enableVisibilityShortcut;                   ///< Should we use a visibility shortcut?  (Degrades quality somewhat)
    bool    enablePermutationSampling;                  ///< Enables permuting the pixels sampled from the previous frame (noisier but more denoiser friendly).

    // Parameters only valid during shading (i.e., after calling RTXDI::update() in your C++ code).
    uint    finalShadingReservoir;                      ///< Reservoir where the final samples are stored (needed to extract them for the user).
#if RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
    bool    enable_pointwise_log_density_kl_analysis;                 ///< Enable spatial reuse pointwise log-density KL analysis output.
    uint    pointwise_log_density_kl_iteration;                       ///< Spatial resampling iteration currently being executed.
#endif

    // Texture and buffer resources used in the RTXDI bridge.
    StructuredBuffer<PackedPolymorphicLight> lightInfo;             ///< Buffer storing information about all the lights in the scene.
    RWBuffer<uint2> risBuffer;                                      ///< Buffer storing presampled light tiles.
    RWStructuredBuffer<PackedPolymorphicLight> compactLightInfo;    ///< Optional buffer storing compact light info for samples in the light tile buffer for improved coherence.
    RWStructuredBuffer<PackedSurfaceData> surfaceData;              ///< Buffer storing the surface data for the current and previous frames.
    Buffer<float2> neighborOffsets;                                 ///< Buffer storing a poisson(-ish) distribution of offsets for sampling randomized neighbors.
    RWStructuredBuffer<RTXDI_PackedReservoir> reservoirs;           ///< Buffer storing reservoirs.
#if RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
    RWStructuredBuffer<RTXDI_PointwiseLogDensityKLRecord> pointwise_log_density_kl_records;   ///< Per-pixel spatial reuse pointwise log-density KL analysis records.
#endif
    Texture2D<float2> motionVectors;                                ///< Texture storing screen-space motion vectors.

    Texture2D localLightPdfTexture;                     ///< PDF texture for sampling local lights (emissive triangles, local analytical lights).
    Texture2D envLightLuminanceTexture;                 ///< Luminance texture for evaluating the environment light.
    Texture2D envLightPdfTexture;                       ///< PDF texture for sampling environment light.
};

// HACK: PolymorphicLight.slang contains light sampling functions accessing data in gRTXDI.
// We also use PolymorphicLight.slang in the LightUpdater.cs.slang module for setting up
// light information. The global gRTXDI resources are not available there, so we disable
// the light sampling functions by default.
// Here, we enable the light sampling functions and #include the module rather than
// importing it, so all the code is inlined into this module.
#define RTXDI_POLYMORPHIC_LIGHT_SAMPLING
#include "PolymorphicLight.slang"

#include "RTXDIApplicationBridge.slangh"

// The following defines are needed by ResamplingFunctions.hlsli.

// Define buffers for RTXDI to access data from.
#define RTXDI_RIS_BUFFER gRTXDI.risBuffer
#define RTXDI_LIGHT_RESERVOIR_BUFFER gRTXDI.reservoirs
#define RTXDI_NEIGHBOR_OFFSETS_BUFFER gRTXDI.neighborOffsets

// Settings needed to use the boiling filter.
#define RTXDI_ENABLE_BOILING_FILTER
#define RTXDI_BOILING_FILTER_GROUP_SIZE kRTXDIGroupSize

#include "rtxdi/ResamplingFunctions.hlsli"

#else // RTXDI_INSTALLED

struct RTXDI {};

#endif // RTXDI_INSTALLED

/** Public interface to the RTXDI module.
    Note: All of these functions are no-ops if the RTXDI SDK is not installed.
*/
extension RTXDI
{
    /** Set the per-pixel surface data required for RTXDI at valid surface hits.
        Note: The provided position should be save to trace visibility rays from (i.e. is offseted from the true surface).
        \param[in] pixel Pixel coordinate.
        \param[in] position Position in world-space.
        \param[in] normal Shading normal in world-space.
        \param[in] diffuse Diffuse albedo.
        \param[in] specular Specular albedo.
        \param[in] specularRoughness Specular roughness (linear).
    */
    void setSurfaceData(const uint2 pixel, const float3 position, const float3 normal, const float3 diffuse, const float3 specular, const float specularRoughness)
    {
#if RTXDI_INSTALLED
        if (any(pixel >= gRTXDI.frameDim)) return;

        // Compute buffer index based on pixel and currently used surface buffer index.
        uint bufferIdx = pixel.x + (pixel.y * gRTXDI.frameDim.x) + gRTXDI.currentSurfaceBufferIndex * gRTXDI.pixelCount;

        SurfaceData sd = {};
        sd.position = position;
        sd.normal = normal;
        sd.viewDepth = distance(gScene.camera.getPosition(), position);

        float diffuseWeight = luminance(diffuse);
        float specularWeight = luminance(specular);
        float sumWeights = diffuseWeight + specularWeight;
        float diffuseProb = sumWeights < 1e-7f ? 1.f : (diffuseWeight / sumWeights);

        sd.diffuse = diffuseWeight;
        sd.specular = specularWeight;
        sd.diffuseProb = diffuseProb;
        sd.roughness = specularRoughness;

        // Store surface data.
        gRTXDI.surfaceData[bufferIdx] = sd.pack();
#endif
    }

    /** Mark pixel as containing no valid surface data.
       \param[in] pixel Pixel coordinate.
    */
    void setInvalidSurfaceData(uint2 pixel)
    {
#if RTXDI_INSTALLED
        if (any(pixel >= gRTXDI.frameDim)) return;

        // Compute buffer index based on pixel and currently used surface buffer index.
        uint bufferIdx = pixel.x + (pixel.y * gRTXDI.frameDim.x) + gRTXDI.currentSurfaceBufferIndex * gRTXDI.pixelCount;

        // Store invalid surface data.
        gRTXDI.surfaceData[bufferIdx] = SurfaceData().pack();
#endif
    }

    /** Get the final sample for the given pixel computed using RTXDI.
        Note: The returned incident radiance is pre-divided by the PDF.
        \param[in] pixel Pixel coordinate.
        \param[out] dir Direction to light in world-space.
        \param[out] distance Distance to light.
        \param[out] Li Weighted unoccluded incident radiance (i.e., incident radiance / pdf)
        \return Returns true if a valid sample was returned.
    */
    bool getFinalSample(uint2 pixel, out float3 dir, out float distance, out float3 Li)
    {
#if RTXDI_INSTALLED
        // Get the final sample from RTXDI.
        RAB_Surface surface;
        RAB_LightSample lightSample;
        bool isValid = gRTXDI.getFinalSample(pixel, surface, lightSample, Li);

        // Return data.
        dir = lightSample.direction;
        distance = lightSample.distance - gRTXDI.rayEpsilon;
        return isValid;
#else
        dir = float3(0.f);
        distance = 0.f;
        Li = float3(0.f);
        return false;
#endif
    }
}

#if RTXDI_INSTALLED

/** "Private" interface to the RTXDI module.
    Note: The entire private API is not defined if RTXDI is not installed, as they all
    use RTXDI structures during computation and/or function input or output parameters.
*/
extension RTXDI
{
    /** Generate initial light sample candidates, select one to store in the reservoir.
    */
    void generateCandidates(uint2 pixelID, uint outputReservoirIndex)
    {
        uint2 pixelPosition = RTXDI_ReservoirToPixelPos(pixelID, gRTXDI.params);
        printSetPixel(pixelPosition);

        // Initialize random samplers.
        RAB_RandomSamplerState rng = RAB_InitRandomSampler(pixelPosition, 2);
        RAB_RandomSamplerState tileRng = RAB_InitRandomSampler(pixelPosition / RTXDI_TILE_SIZE_IN_PIXELS, 3);

        // Load surface data.
        RAB_Surface surface = RAB_GetGBufferSurface(pixelPosition, false);

        RTXDI_SampleParameters sampleParams = RTXDI_InitSampleParameters(
            0, // Number of samples to take from ReGIR.
            gRTXDI.localLightCandidateCount,
            gRTXDI.infiniteLightCandidateCount,
            gRTXDI.envLightCandidateCount,
            gRTXDI.brdfCandidateCount,
            gRTXDI.brdfCutoff,
            0.001f);

        // Generate initial candidates.
        RAB_LightSample lightSample;
        RTXDI_Reservoir reservoir = RTXDI_SampleLightsForSurface(
            rng, tileRng, surface, sampleParams, gRTXDI.params, lightSample);

        // Store selected light sample in a reservoir for later reuse and shading.
        RTXDI_StoreReservoir(reservoir, gRTXDI.params, pixelID, outputReservoirIndex);
    }

    /** Trace a visibility ray from the primary hit surface to the light sample in the reservoir.
        Update the reservoir if the light is not visible.
    */
    void testCandidateVisibility(uint2 pixelID, uint reservoirIndex)
    {
        // Load surface data and reservoir containing the light sample.
        RAB_Surface surface = RAB_GetGBufferSurface(RTXDI_ReservoirToPixelPos(pixelID, gRTXDI.params), false);
        RTXDI_Reservoir reservoir = RTXDI_LoadReservoir(gRTXDI.params, pixelID, reservoirIndex);

        if (RAB_IsSurfaceValid(surface) && RTXDI_IsValidReservoir(reservoir))
        {
            // Get the light sample, so we have data to construct our visibility query
            RAB_LightInfo lightInfo = RAB_LoadLightInfo(RTXDI_GetReservoirLightIndex(reservoir), false);
            RAB_LightSample lightSample = RAB_SamplePolymorphicLight(lightInfo, surface, RTXDI_GetReservoirSampleUV(reservoir));

            // Trace a visibility ray and update the reservoir.
            if (!RAB_GetConservativeVisibility(surface, lightSample))
            {
                RTXDI_StoreVisibilityInReservoir(reservoir, 0, true);
                RTXDI_StoreReservoir(reservoir, gRTXDI.params, pixelID, reservoirIndex);
            }
        }
    }

    /** Presample local lights into presampled light tiles.
    */
    void presampleLocalLights(uint2 threadId)
    {
        uint2 texDim;
        gRTXDI.localLightPdfTexture.GetDimensions(texDim.x, texDim.y);

        RAB_RandomSamplerState rng = RAB_InitRandomSampler(threadId.xy, 0);

        RTXDI_PresampleLocalLights(
            rng,
            gRTXDI.localLightPdfTexture,
            texDim,
            threadId.y,         // tileIndex [0...tileCount)
            threadId.x,         // sampleInTile [0...tileSize)
            gRTXDI.params);
    }

    /** Presample environment light into presampled light tiles.
    */
    void presampleEnvLight(uint2 threadId)
    {
        uint2 texDim;
        gRTXDI.envLightPdfTexture.GetDimensions(texDim.x, texDim.y);

        RAB_RandomSamplerState rng = RAB_InitRandomSampler(threadId.xy, 1);

        RTXDI_PresampleEnvironmentMap(
            rng,
            gRTXDI.envLightPdfTexture,
            texDim,
            threadId.y,         // tileIndex [0...tileCount)
            threadId.x,         // sampleInTile [0...tileSize)
            gRTXDI.params);
    }

#if RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
    /** Pointwise log-density KL value for the incoming neighbour sample x:
        log(p_current(x) / q_neighbour(x)).
    */
    float calculate_pointwise_log_density_kl(float p_current_x_incoming, float q_neighbour_x_incoming)
    {
        const float epsilon = 1e-20f;
        return log((p_current_x_incoming + epsilon) / (q_neighbour_x_incoming + epsilon));
    }

    void clear_pointwise_log_density_kl_record(uint2 pixel_position)
    {
        if (!gRTXDI.enable_pointwise_log_density_kl_analysis || any(pixel_position >= gRTXDI.frameDim))
        {
            return;
        }

        uint record_index = pixel_position.x + pixel_position.y * gRTXDI.frameDim.x;
        RTXDI_PointwiseLogDensityKLRecord record = {};
        gRTXDI.pointwise_log_density_kl_records[record_index] = record;
    }

    void store_pointwise_log_density_kl_record(
        uint2 pixel_position,
        int2 neighbour_position,
        uint replacement_count,
        RTXDI_Reservoir center_sample,
        RTXDI_Reservoir incoming_sample,
        RAB_LightSample center_light_sample,
        RAB_LightSample incoming_light_sample_at_current,
        RAB_LightSample incoming_light_sample_at_neighbour,
        float center_target_pdf,
        float incoming_target_pdf_at_current,
        float incoming_target_pdf_at_neighbour)
    {
        if (!gRTXDI.enable_pointwise_log_density_kl_analysis || replacement_count == 0 || any(pixel_position >= gRTXDI.frameDim))
        {
            return;
        }

        float pointwise_log_density_kl = calculate_pointwise_log_density_kl(incoming_target_pdf_at_current, incoming_target_pdf_at_neighbour);
        float2 center_uv = RTXDI_GetReservoirSampleUV(center_sample);
        float2 incoming_uv = RTXDI_GetReservoirSampleUV(incoming_sample);

        RTXDI_PointwiseLogDensityKLRecord record;
        record.pixel_and_neighbour = uint4(pixel_position.x, pixel_position.y, uint(neighbour_position.x), uint(neighbour_position.y));
        record.frame_iteration_and_counts = uint4(gRTXDI.frameIndex, gRTXDI.pointwise_log_density_kl_iteration, replacement_count, 1);
        record.light_and_m = uint4(RTXDI_GetReservoirLightIndex(center_sample), RTXDI_GetReservoirLightIndex(incoming_sample), uint(center_sample.M), uint(incoming_sample.M));
        record.metrics = float4(pointwise_log_density_kl, incoming_target_pdf_at_current, incoming_target_pdf_at_neighbour, center_target_pdf);
        record.light_data = float4(luminance(center_light_sample.Li), luminance(incoming_light_sample_at_current.Li), luminance(incoming_light_sample_at_neighbour.Li), RTXDI_GetReservoirInvPdf(incoming_sample));
        record.sample_uv = float4(center_uv.x, center_uv.y, incoming_uv.x, incoming_uv.y);

        uint record_index = pixel_position.x + pixel_position.y * gRTXDI.frameDim.x;
        gRTXDI.pointwise_log_density_kl_records[record_index] = record;
    }

    RTXDI_Reservoir spatial_resampling_with_pointwise_log_density_kl_analysis(
        uint2 pixel_position,
        RAB_Surface center_surface,
        RTXDI_Reservoir center_sample,
        RAB_RandomSamplerState rng,
        RTXDI_SpatialResamplingParameters sparams,
        RTXDI_ResamplingRuntimeParameters params,
        inout RAB_LightSample selected_light_sample)
    {
        if (sparams.biasCorrectionMode == RTXDI_BIAS_CORRECTION_PAIRWISE)
        {
            return RTXDI_SpatialResampling(pixel_position, center_surface, center_sample, rng, sparams, params, selected_light_sample);
        }

        RTXDI_Reservoir state = RTXDI_EmptyReservoir();
        int selected = -1;
        RAB_LightInfo selected_light = RAB_EmptyLightInfo();
        RAB_LightSample center_light_sample = RAB_EmptyLightSample();

        float center_target_pdf = 0.0f;
        if (RTXDI_IsValidReservoir(center_sample))
        {
            selected_light = RAB_LoadLightInfo(RTXDI_GetReservoirLightIndex(center_sample), false);
            center_light_sample = RAB_SamplePolymorphicLight(selected_light, center_surface, RTXDI_GetReservoirSampleUV(center_sample));
            center_target_pdf = RAB_GetLightSampleTargetPdfForSurface(center_light_sample, center_surface);
        }

        RTXDI_CombineReservoirs(state, center_sample, 0.5f, center_sample.targetPdf);

        uint start_idx = uint(RAB_GetNextRandom(rng) * params.neighborOffsetMask);
        uint num_spatial_samples = sparams.numSamples;
        if (center_sample.M < sparams.targetHistoryLength)
        {
            num_spatial_samples = max(sparams.numDisocclusionBoostSamples, num_spatial_samples);
        }
        num_spatial_samples = min(num_spatial_samples, 32);

        uint cached_result = 0;
        uint replacement_count = 0;
        int2 selected_neighbour_position = int2(-1, -1);
        RTXDI_Reservoir selected_incoming_sample = RTXDI_EmptyReservoir();
        RAB_LightSample selected_incoming_light_sample_at_current = RAB_EmptyLightSample();
        RAB_LightSample selected_incoming_light_sample_at_neighbour = RAB_EmptyLightSample();
        float selected_incoming_target_pdf_at_current = 0.f;
        float selected_incoming_target_pdf_at_neighbour = 0.f;

        for (uint i = 0; i < num_spatial_samples; ++i)
        {
            uint sample_idx = (start_idx + i) & params.neighborOffsetMask;
            int2 spatial_offset = int2(float2(RTXDI_NEIGHBOR_OFFSETS_BUFFER[sample_idx].xy) * sparams.samplingRadius);
            int2 idx = int2(pixel_position) + spatial_offset;

            if (!RTXDI_IsActiveCheckerboardPixel(idx, false, params))
            {
                idx.x += (idx.y & 1) != 0 ? 1 : -1;
            }

            RAB_Surface neighbour_surface = RAB_GetGBufferSurface(idx, false);

            if (!RAB_IsSurfaceValid(neighbour_surface))
            {
                continue;
            }

            if (!RTXDI_IsValidNeighbor(RAB_GetSurfaceNormal(center_surface), RAB_GetSurfaceNormal(neighbour_surface),
                                       RAB_GetSurfaceLinearDepth(center_surface), RAB_GetSurfaceLinearDepth(neighbour_surface),
                sparams.normalThreshold, sparams.depthThreshold))
            {
                continue;
            }

            if (!RAB_AreMaterialsSimilar(center_surface, neighbour_surface))
            {
                continue;
            }

            uint2 neighbour_reservoir_pos = RTXDI_PixelPosToReservoir(idx, params);
            RTXDI_Reservoir neighbour_sample = RTXDI_LoadReservoir(params, neighbour_reservoir_pos, sparams.sourceBufferIndex);
            neighbour_sample.spatialDistance += spatial_offset;

            cached_result |= (1u << uint(i));

            RAB_LightInfo candidate_light = RAB_EmptyLightInfo();
            float neighbour_weight = 0.0f;
            RAB_LightSample candidate_light_sample_at_current = RAB_EmptyLightSample();
            RAB_LightSample candidate_light_sample_at_neighbour = RAB_EmptyLightSample();
            float candidate_target_pdf_at_neighbour = 0.0f;
            if (RTXDI_IsValidReservoir(neighbour_sample))
            {
                candidate_light = RAB_LoadLightInfo(RTXDI_GetReservoirLightIndex(neighbour_sample), false);
                float2 candidate_uv = RTXDI_GetReservoirSampleUV(neighbour_sample);
                candidate_light_sample_at_current = RAB_SamplePolymorphicLight(candidate_light, center_surface, candidate_uv);
                candidate_light_sample_at_neighbour = RAB_SamplePolymorphicLight(candidate_light, neighbour_surface, candidate_uv);
                neighbour_weight = RAB_GetLightSampleTargetPdfForSurface(candidate_light_sample_at_current, center_surface);
                candidate_target_pdf_at_neighbour = RAB_GetLightSampleTargetPdfForSurface(candidate_light_sample_at_neighbour, neighbour_surface);
            }

            if (RTXDI_CombineReservoirs(state, neighbour_sample, RAB_GetNextRandom(rng), neighbour_weight))
            {
                selected = int(i);
                selected_light = candidate_light;
                selected_light_sample = candidate_light_sample_at_current;
                selected_neighbour_position = idx;
                selected_incoming_sample = neighbour_sample;
                selected_incoming_light_sample_at_current = candidate_light_sample_at_current;
                selected_incoming_light_sample_at_neighbour = candidate_light_sample_at_neighbour;
                selected_incoming_target_pdf_at_current = neighbour_weight;
                selected_incoming_target_pdf_at_neighbour = candidate_target_pdf_at_neighbour;
                replacement_count++;
            }
        }

        if (RTXDI_IsValidReservoir(state))
        {
#if RTXDI_ALLOWED_BIAS_CORRECTION >= RTXDI_BIAS_CORRECTION_BASIC
            if (sparams.biasCorrectionMode >= RTXDI_BIAS_CORRECTION_BASIC)
            {
                float pi = state.targetPdf;
                float pi_sum = state.targetPdf * center_sample.M;

                for (uint i = 0; i < num_spatial_samples; ++i)
                {
                    if ((cached_result & (1u << uint(i))) == 0)
                    {
                        continue;
                    }

                    uint sample_idx = (start_idx + i) & params.neighborOffsetMask;
                    int2 idx = int2(pixel_position) + int2(float2(RTXDI_NEIGHBOR_OFFSETS_BUFFER[sample_idx].xy) * sparams.samplingRadius);

                    if (!RTXDI_IsActiveCheckerboardPixel(idx, false, params))
                    {
                        idx.x += (idx.y & 1) != 0 ? 1 : -1;
                    }

                    RAB_Surface neighbour_surface = RAB_GetGBufferSurface(idx, false);
                    const RAB_LightSample selected_sample_at_neighbour = RAB_SamplePolymorphicLight(selected_light, neighbour_surface, RTXDI_GetReservoirSampleUV(state));
                    float ps = RAB_GetLightSampleTargetPdfForSurface(selected_sample_at_neighbour, neighbour_surface);

#if RTXDI_ALLOWED_BIAS_CORRECTION >= RTXDI_BIAS_CORRECTION_RAY_TRACED
                    if (sparams.biasCorrectionMode == RTXDI_BIAS_CORRECTION_RAY_TRACED && ps > 0)
                    {
                        if (!RAB_GetConservativeVisibility(neighbour_surface, selected_sample_at_neighbour))
                        {
                            ps = 0;
                        }
                    }
#endif

                    uint2 neighbour_reservoir_pos = RTXDI_PixelPosToReservoir(idx, params);
                    RTXDI_Reservoir neighbour_sample = RTXDI_LoadReservoir(params, neighbour_reservoir_pos, sparams.sourceBufferIndex);

                    pi = selected == i ? ps : pi;
                    pi_sum += ps * neighbour_sample.M;
                }

                RTXDI_FinalizeResampling(state, pi, pi_sum);
            }
            else
#endif
            {
                RTXDI_FinalizeResampling(state, 1.0, state.M);
            }
        }

        store_pointwise_log_density_kl_record(
            pixel_position,
            selected_neighbour_position,
            replacement_count,
            center_sample,
            selected_incoming_sample,
            center_light_sample,
            selected_incoming_light_sample_at_current,
            selected_incoming_light_sample_at_neighbour,
            center_target_pdf,
            selected_incoming_target_pdf_at_current,
            selected_incoming_target_pdf_at_neighbour);

        return state;
    }
#endif

    /** Perform spatial resampling.
    */
    void doSpatialResampling(uint2 pixelID, uint inReservoirIndex, uint outReservoirIndex)
    {
        uint2 pixelPosition = RTXDI_ReservoirToPixelPos(pixelID, gRTXDI.params);

#if RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
        clear_pointwise_log_density_kl_record(pixelPosition);
#endif

        // Initialize random sampler.
        RAB_RandomSamplerState rng = RAB_InitRandomSampler(pixelPosition, 4);

        // Load surface data.
        RAB_Surface surface = RAB_GetGBufferSurface(pixelPosition, false);

        RTXDI_Reservoir reservoir = {};

        if (RAB_IsSurfaceValid(surface))
        {
            // Load reservoir at the current pixel.
            RTXDI_Reservoir centerReservoir = RTXDI_LoadReservoir(gRTXDI.params, pixelID, inReservoirIndex);

            // Setup resampling parameters.
            RTXDI_SpatialResamplingParameters sparams;
            sparams.sourceBufferIndex = inReservoirIndex;
            sparams.numSamples = gRTXDI.spatialSampleCount;
            sparams.numDisocclusionBoostSamples = gRTXDI.disocclusionSampleCount;
            sparams.targetHistoryLength = gRTXDI.maxHistoryLength;
            sparams.biasCorrectionMode = gRTXDI.biasCorrectionMode;
            sparams.samplingRadius = gRTXDI.samplingRadius;
            sparams.depthThreshold = gRTXDI.depthThreshold;
            sparams.normalThreshold = gRTXDI.normalThreshold;

            // Execute resampling.
            RAB_LightSample selectedSample = {};
#if RTXDI_ENABLE_POINTWISE_LOG_DENSITY_KL_ANALYSIS
            if (gRTXDI.enable_pointwise_log_density_kl_analysis)
            {
                reservoir = spatial_resampling_with_pointwise_log_density_kl_analysis(pixelPosition, surface, centerReservoir, rng, sparams, gRTXDI.params, selectedSample);
            }
            else
            {
                reservoir = RTXDI_SpatialResampling(pixelPosition, surface, centerReservoir, rng, sparams, gRTXDI.params, selectedSample);
            }
#else
            reservoir = RTXDI_SpatialResampling(pixelPosition, surface, centerReservoir,
                rng, sparams, gRTXDI.params, selectedSample);
#endif
        }

        // Store selected light sample in the output reservoir.
        RTXDI_StoreReservoir(reservoir, gRTXDI.params, pixelID, outReservoirIndex);
    }

    /** Perform temporal resampling.
    */
    void doTemporalResampling(uint2 pixelID, uint2 groupId, uint candidateReservoirIndex, uint priorFrameReservoirIndex, uint outReservoirIndex)
    {
        uint2 pixelPosition = RTXDI_ReservoirToPixelPos(pixelID, gRTXDI.params);

        // Initialize random sampler.
        RAB_RandomSamplerState rng = RAB_InitRandomSampler(pixelPosition, 4);

        // Load surface data.
        RAB_Surface surface = RAB_GetGBufferSurface(pixelPosition, false);

        RTXDI_Reservoir reservoir = {};

        if (RAB_IsSurfaceValid(surface))
        {
            // Load reservoir containing the initial candidate at the current pixel.
            RTXDI_Reservoir candidateReservoir = RTXDI_LoadReservoir(gRTXDI.params, pixelID, candidateReservoirIndex);

            // Setup resampling parameters.
            RTXDI_TemporalResamplingParameters tparams;
            tparams.screenSpaceMotion = float3(gRTXDI.motionVectors[pixelPosition] * gRTXDI.frameDim, 0.f); // TODO handle linear z
            tparams.sourceBufferIndex = priorFrameReservoirIndex;
            tparams.maxHistoryLength = gRTXDI.maxHistoryLength;
            tparams.biasCorrectionMode = gRTXDI.biasCorrectionMode;
            tparams.depthThreshold = gRTXDI.depthThreshold;
            tparams.normalThreshold = gRTXDI.normalThreshold;
            tparams.enableVisibilityShortcut = gRTXDI.enableVisibilityShortcut;
            tparams.enablePermutationSampling = gRTXDI.enablePermutationSampling;

            // Execute resampling.
            RAB_LightSample selectedSample = {};
            int2 selectedSamplePos = 0;
            reservoir = RTXDI_TemporalResampling(pixelPosition, surface, candidateReservoir,
                rng, tparams, gRTXDI.params, selectedSamplePos, selectedSample);
        }

        // If requested (and if we're in a compute shader), spawn a filter to surpress boiling.
#ifdef RTXDI_ENABLE_BOILING_FILTER
        if (gRTXDI.boilingFilterStrength > 0)
        {
            RTXDI_BoilingFilter(groupId, gRTXDI.boilingFilterStrength, gRTXDI.params, reservoir);
        }
#endif

        // Store selected light sample in the output reservoir.
        RTXDI_StoreReservoir(reservoir, gRTXDI.params, pixelID, outReservoirIndex);
    }

    /** Perform spatio-temporal resampling.
    */
    void doSpatiotemporalResampling(uint2 pixelID, uint2 groupId, uint candidateReservoirIndex, uint priorFrameReservoirIndex, uint outReservoirIndex)
    {
        uint2 pixelPosition = RTXDI_ReservoirToPixelPos(pixelID, gRTXDI.params);

        // Initialize random sampler.
        RAB_RandomSamplerState rng = RAB_InitRandomSampler(pixelPosition, 4);

        // Load surface data.
        RAB_Surface surface = RAB_GetGBufferSurface(pixelPosition, false);

        RTXDI_Reservoir reservoir = {};

        if (RAB_IsSurfaceValid(surface))
        {
            // Load reservoir containing the initial candidate at the current pixel.
            RTXDI_Reservoir candidateReservoir = RTXDI_LoadReservoir(gRTXDI.params, pixelID, candidateReservoirIndex);

            // Setup resampling parameters.
            RTXDI_SpatioTemporalResamplingParameters stparams;
            stparams.screenSpaceMotion = float3(gRTXDI.motionVectors[pixelPosition] * gRTXDI.frameDim, 0.f); // TODO handle linear z
            stparams.sourceBufferIndex = priorFrameReservoirIndex;
            stparams.maxHistoryLength = gRTXDI.maxHistoryLength;
            stparams.biasCorrectionMode = gRTXDI.biasCorrectionMode;
            stparams.depthThreshold = gRTXDI.depthThreshold;
            stparams.normalThreshold = gRTXDI.normalThreshold;
            stparams.numSamples = gRTXDI.spatialSampleCount + 1;
            stparams.numDisocclusionBoostSamples = gRTXDI.disocclusionSampleCount;
            stparams.samplingRadius = gRTXDI.samplingRadius;
            stparams.enableVisibilityShortcut = gRTXDI.enableVisibilityShortcut;
            stparams.enablePermutationSampling = gRTXDI.enablePermutationSampling;

            // Execute resampling.
            RAB_LightSample selectedSample = {};
            int2 selectedSamplePos = 0;
            reservoir = RTXDI_SpatioTemporalResampling(pixelPosition, surface, candidateReservoir,
                rng, stparams, gRTXDI.params, selectedSamplePos, selectedSample);
        }

        // If requested (and if we're in a compute shader), spawn a filter to surpress boiling.
#ifdef RTXDI_ENABLE_BOILING_FILTER
        if (gRTXDI.boilingFilterStrength > 0)
        {
            RTXDI_BoilingFilter(groupId, gRTXDI.boilingFilterStrength, gRTXDI.params, reservoir);
        }
#endif

        // Store selected light sample in the output reservoir.
        RTXDI_StoreReservoir(reservoir, gRTXDI.params, pixelID, outReservoirIndex);
    }

    /** Returns the final sample; a more cryptic form of getFinalSample(), from above, exposing RTXDI bridge structures
        \param[in]  pixel Pixel coordinate.
        \param[out] surface An RTXDI RAB_Surface structure at this pixel.
        \param[out] lightSample An RTXDI RAB_LightSample structure for the final selected light.
        \param[out] Li Weighted unoccluded incident radiance (i.e., incident radiance / pdf)
        \return Returns true if a valid sample was returned.
    */
    bool getFinalSample(uint2 pixel, out RAB_Surface surface, out RAB_LightSample lightSample, out float3 Li)
    {
        // Zero initialize out parameters.
        lightSample = {};
        Li = {};

        // Load surface data and reservoir containing the final light sample.
        uint2 pixelPosition = RTXDI_ReservoirToPixelPos(pixel, gRTXDI.params);
        surface = RAB_GetGBufferSurface(pixelPosition, false);
        RTXDI_Reservoir reservoir = RTXDI_LoadReservoir(gRTXDI.params, pixel, gRTXDI.finalShadingReservoir);

        // Abort if we don't have a valid surface or reservoir.
        if (!RAB_IsSurfaceValid(surface) || !RTXDI_IsValidReservoir(reservoir)) return false;

        // Load the selected light and the specific light sample on it.
        uint lightIdx = RTXDI_GetReservoirLightIndex(reservoir);
        float2 lightUV = RTXDI_GetReservoirSampleUV(reservoir);
        RAB_LightInfo lightInfo = RAB_LoadLightInfo(lightIdx, false);
        lightSample = lightInfo.calcSample(surface.position, lightUV, false); // Make sure to sample full RGB incident radiance.

        // Compute incident radiance pre-divided by the PDF.
        // The incident radiance returned from the light sample is already pre-divided by the PDF.
        // We only need to apply the inverse PDF from the reservoir.
        Li = lightSample.Li * RTXDI_GetReservoirInvPdf(reservoir);

        return true;
    }
}

#endif // RTXDI_INSTALLED

// We use global resources such that RTXDI can access them.
ParameterBlock<RTXDI> gRTXDI;
