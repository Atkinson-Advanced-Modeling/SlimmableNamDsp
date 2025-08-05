#pragma once
// Abstract class for adjustable-size NAMs with any architecture that defines size adjustment.

#include <memory>

#include "../../NeuralAmpModelerCore/NAM/dsp.h"
#include "../../NeuralAmpModelerCore/NAM/wavenet.h"

#include "_wavenet.h"

namespace nam
{
namespace adjustable
{
namespace wavenet
{
// Adjustable WaveNet model.
class Model : public ::nam::DSP
{
public:
  // From a template model
  Model(std::unique_ptr<nam::adjustable::wavenet::TemplateModel> model, const double expected_sample_rate)
  : DSP(expected_sample_rate)
  {
    mTemplateModel = std::move(model);
    AdjustSize(mTemplateModel->GetMaxAdjustedSize());
  };
  virtual ~Model() = default;
  void AdjustSize(const int size)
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
  std::unique_ptr<nam::adjustable::wavenet::TemplateModel> mTemplateModel = nullptr;
  // And the adjusted-size model that's currently in use.
  std::unique_ptr<nam::wavenet::WaveNet> mAdjustedModel = nullptr;
  // Staging area
  std::unique_ptr<nam::wavenet::WaveNet> mAdjustedModelStaged = nullptr;

  int lastSize = -1;
};
}; // namespace wavenet
}; // namespace adjustable
}; // namespace nam
