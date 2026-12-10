# Append the companion target without regenerating IDs or losing local iOS build settings.
require 'xcodeproj'
require 'json'
if Xcodeproj::Constants::LAST_KNOWN_OBJECT_VERSION < 60
  Xcodeproj::Constants.send(:remove_const, :LAST_KNOWN_OBJECT_VERSION)
  Xcodeproj::Constants.const_set(:LAST_KNOWN_OBJECT_VERSION, 60)
end

# Compatibility with the system xcodeproj used by the existing generator.
unless defined?(Xcodeproj::Project::Object::XCLocalSwiftPackageReference)
  module Xcodeproj::Project::Object
    class XCLocalSwiftPackageReference < XCRemoteSwiftPackageReference
      attribute :relative_path, String
    end
  end
end

module BlackBearWatchTarget
  module_function

  # Both apps are written in Traditional Chinese only. Declare it, so iOS shows system text (Cancel buttons,
  # dates, the share sheet) in zh-Hant instead of the English fallback, and the App Store lists the language.
  def localize(project, target, group)
    project.root_object.development_region = 'zh-Hant'
    project.root_object.known_regions = %w[zh-Hant Base]
    return if group.children.any? { |child| child.display_name == 'InfoPlist.strings' }
    variant = group.new_variant_group('InfoPlist.strings')
    variant.new_reference('zh-Hant.lproj/InfoPlist.strings').name = 'zh-Hant'
    target.resources_build_phase.add_file_reference(variant)
  end

  def install(project, app, embed: false)
    existing = project.targets.find { |target| target.name == 'BlackBearWatch' }
    target = existing || project.new_target(:application, 'BlackBearWatch', :watchos, '11.0')
    unless existing
      group = project.main_group.new_group('WatchApp', 'WatchApp')
      target.add_file_references(Dir.glob('WatchApp/*.swift').sort.map { |src| group.new_file(File.basename(src)) })
      # Shared with the iOS app: the watch-to-iPhone packet format.
      core = project.main_group.find_subpath('Core', true)
      core.set_path('Core') unless core.path
      packet = core.files.find { |f| f.path == 'WatchPacket.swift' } || core.new_file('WatchPacket.swift')
      target.add_file_references([packet])
      %w[Assets.xcassets PrivacyInfo.xcprivacy].each do |asset|
        target.resources_build_phase.add_file_reference(group.new_file(asset))
      end
      phase = target.new_shell_script_build_phase('Embed verified BlackBear Flash')
      phase.shell_path = '/bin/bash'
      phase.shell_script = 'exec /bin/bash "$SRCROOT/Tools/embed_watch_flash.sh"'
      phase.always_out_of_date = '1'
    end
    localize(project, target, project.main_group.find_subpath('WatchApp'))
    target.build_configurations.each do |c|
      host = app.build_settings(c.name)
      c.build_settings.merge!({
        'PRODUCT_BUNDLE_IDENTIFIER' => host.fetch('PRODUCT_BUNDLE_IDENTIFIER') + '.watchkitapp',
        'INFOPLIST_KEY_WKCompanionAppBundleIdentifier' => host.fetch('PRODUCT_BUNDLE_IDENTIFIER'),
        'INFOPLIST_KEY_WKApplication' => 'YES',
        'INFOPLIST_KEY_WKRunsIndependentlyOfCompanionApp' => 'YES',
        'INFOPLIST_KEY_NSMicrophoneUsageDescription' => '在 Apple Watch 錄下你的聽寫，並在錶上離線辨識。',
        'INFOPLIST_KEY_CFBundleDisplayName' => '黑熊聽寫',
        'GENERATE_INFOPLIST_FILE' => 'YES',
        # Background audio: a dictation keeps recording after the wrist is lowered (merged with the generated keys).
        'INFOPLIST_FILE' => 'WatchApp/Info.plist',
        'SWIFT_VERSION' => '5.0',
        'WATCHOS_DEPLOYMENT_TARGET' => '11.0',
        'SDKROOT' => 'watchos',
        'SUPPORTED_PLATFORMS' => 'watchos watchsimulator',
        'TARGETED_DEVICE_FAMILY' => '4',
        'SKIP_INSTALL' => 'YES',
        'ASSETCATALOG_COMPILER_APPICON_NAME' => 'AppIcon',
        'ENABLE_USER_SCRIPT_SANDBOXING' => 'NO',
        'CODE_SIGN_STYLE' => host.fetch('CODE_SIGN_STYLE', 'Automatic'),
        'MARKETING_VERSION' => host.fetch('MARKETING_VERSION'),
        'CURRENT_PROJECT_VERSION' => host.fetch('CURRENT_PROJECT_VERSION'),
        'BLACKBEAR_REQUIRE_WATCH_MODEL' => (embed || c.name == 'Release' ? 'YES' : 'NO')
      })
      c.build_settings['DEVELOPMENT_TEAM'] = host['DEVELOPMENT_TEAM'] if host['DEVELOPMENT_TEAM']
    end
    if embed
      manifest = JSON.parse(File.read('.build/WatchFlash/FlashWatchManifest.json'))
      abort('The verified BlackBear Flash model must be exported first.') unless manifest['testOnly'] == false
      app.add_dependency(target) unless app.dependencies.any? { |dep| dep.target == target }
      phase = app.copy_files_build_phases.find { |p| p.name == 'Embed Watch Content' } ||
        app.new_copy_files_build_phase('Embed Watch Content')
      phase.dst_subfolder_spec = '16'
      phase.dst_path = '$(CONTENTS_FOLDER_PATH)/Watch'
      phase.add_file_reference(target.product_reference) unless phase.files_references.include?(target.product_reference)
    end
    target
  end

  # watchOS UI tests (dictation flow and monkey), run on a watch simulator against BlackBearWatch.
  def ui_tests(project, watch, app)
    existing = project.targets.find { |target| target.name == 'BlackBearWatchUITests' }
    target = existing || project.new_target(:ui_test_bundle, 'BlackBearWatchUITests', :watchos, '11.0')
    unless existing
      # The group that already holds the iOS UI tests (its path is Tests/).
      tests = project.files.find { |f| f.path == 'ProductUITests.swift' }&.parent ||
        project.main_group.find_subpath('Tests', true).tap { |g| g.set_path('Tests') unless g.path }
      file = tests.files.find { |f| f.path == 'WatchUITests.swift' } || tests.new_file('WatchUITests.swift')
      target.add_file_references([file])
      target.add_dependency(watch)
    end
    target.build_configurations.each do |c|
      host = app.build_settings(c.name)
      c.build_settings.merge!({
        'PRODUCT_BUNDLE_IDENTIFIER' => host.fetch('PRODUCT_BUNDLE_IDENTIFIER') + '.watchkitapp.uitests',
        'TEST_TARGET_NAME' => 'BlackBearWatch',
        'GENERATE_INFOPLIST_FILE' => 'YES',
        'SWIFT_VERSION' => '5.0',
        'WATCHOS_DEPLOYMENT_TARGET' => '11.0',
        'SDKROOT' => 'watchos',
        'SUPPORTED_PLATFORMS' => 'watchos watchsimulator',
        'TARGETED_DEVICE_FAMILY' => '4',
        'CODE_SIGN_STYLE' => host.fetch('CODE_SIGN_STYLE', 'Automatic')
      })
      c.build_settings['DEVELOPMENT_TEAM'] = host['DEVELOPMENT_TEAM'] if host['DEVELOPMENT_TEAM']
    end
    target
  end

  def scheme(target, tests = nil)
    scheme = Xcodeproj::XCScheme.new
    scheme.configure_with_targets(target, tests, launch_target: true)
    scheme.save_as('BlackBearLocal.xcodeproj', 'BlackBearWatch', true)
  end
end

if $PROGRAM_NAME == __FILE__
  Dir.chdir(File.expand_path('..', __dir__))
  project = Xcodeproj::Project.open('BlackBearLocal.xcodeproj')
  phone = project.targets.find { |t| t.name == 'BlackBearLocal' } or abort('Missing iOS app target')
  watch = BlackBearWatchTarget.install(project, phone, embed: ARGV.include?('--embed'))
  tests = BlackBearWatchTarget.ui_tests(project, watch, phone)
  project.save
  BlackBearWatchTarget.scheme(watch, tests)
end
