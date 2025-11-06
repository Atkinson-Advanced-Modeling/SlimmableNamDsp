#pragma once
// Abstract class for adjustable-size NAMs with any architecture that defines size adjustment.

#include <memory>
#include <vector>

#include "../../NeuralAmpModelerCore/NAM/dsp.h"
#include "../../NeuralAmpModelerCore/NAM/wavenet.h"
#include "../../NeuralAmpModelerCore/NAM/registry.h"
#include "json.hpp"

#include "_wavenet.h"

namespace nam
{
namespace slimmable
{
namespace wavenet
{
// Adjustable WaveNet model.
class Model : public ::nam::DSP
{
public:
  // From a template model
  Model(std::unique_ptr<nam::slimmable::wavenet::TemplateModel> model, const double expected_sample_rate)
  : DSP(expected_sample_rate)
  {
    mTemplateModel = std::move(model);
    SetSlimmableSize(mTemplateModel->GetMaxAdjustedSize());
  };
  virtual ~Model() = default;
  void SetSlimmableSize(const int size)
  {
    if (size == lastSize)
    {
      return;
    }
    auto temp = mTemplateModel->CreateAdjusted(size);
    temp->Reset(this->GetExpectedSampleRate(), this->GetMaxBufferSize());
    mAdjustedModelStaged = std::move(temp);
    lastSize = size;
  };

  void process(NAM_SAMPLE* input, NAM_SAMPLE* output, const int num_frames) override
  {
    MoveFromStaged();
    mAdjustedModel->process(input, output, num_frames);
  };

  void Reset(const double sampleRate, const int maxBufferSize) override
  {
    MoveFromStaged();
    mAdjustedModel->Reset(sampleRate, maxBufferSize);
  };

private:
  void MoveFromStaged()
  {
    if (mAdjustedModelStaged)
    {
      mAdjustedModel = std::move(mAdjustedModelStaged);
      mAdjustedModelStaged.reset();
    }
  }
  // Keep a template of the model from which we'll create the adjusted versions.
  std::unique_ptr<nam::slimmable::wavenet::TemplateModel> mTemplateModel = nullptr;
  // And the adjusted-size model that's currently in use.
  std::unique_ptr<nam::wavenet::WaveNet> mAdjustedModel = nullptr;
  // Staging area
  std::unique_ptr<nam::wavenet::WaveNet> mAdjustedModelStaged = nullptr;

  int lastSize = -1;
};

// Factory to instantiate from nlohmann json
inline std::unique_ptr<DSP> Factory(const nlohmann::json& config, std::vector<float>& weights,
                                    const double expectedSampleRate)
{
  std::vector<nam::slimmable::wavenet::LayerArrayParams> layer_array_params;
  for (size_t i = 0; i < config["layers"].size(); i++)
  {
    nlohmann::json layer_config = config["layers"][i];
    layer_array_params.push_back(nam::slimmable::wavenet::LayerArrayParams(
      layer_config["input_size"], layer_config["condition_size"], layer_config["head_size"], layer_config["channels"],
      layer_config["kernel_size"], layer_config["dilations"], layer_config["activation"], layer_config["gated"],
      layer_config["head_bias"]));
  }
  const bool with_head = !config["head"].is_null();
  const float head_scale = config["head_scale"];
  auto template_model = std::make_unique<nam::slimmable::wavenet::TemplateModel>(
    layer_array_params, head_scale, with_head, weights, expectedSampleRate);
  return std::make_unique<nam::slimmable::wavenet::Model>(std::move(template_model), expectedSampleRate);
}
}; // namespace wavenet
}; // namespace slimmable
}; // namespace nam
