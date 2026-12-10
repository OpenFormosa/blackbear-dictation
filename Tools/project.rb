require 'xcodeproj'
require 'fileutils'
require_relative 'watch_target'
Dir.chdir(File.expand_path('..', __dir__))
BUILD = '19'
# Local choices live in the existing project, not here: keep them when regenerating.
LOCAL_KEYS = %w[DEVELOPMENT_TEAM BLACKBEAR_EMBED_PACK BLACKBEAR_MODEL_BUDGET_BYTES]
local = Hash.new { |h, k| h[k] = {} }
embedded_watch = false
if File.exist?('BlackBearLocal.xcodeproj/project.pbxproj')
  old = Xcodeproj::Project.open('BlackBearLocal.xcodeproj')
  old_app = old.targets.find { |t| t.name == 'BlackBearLocal' }
  if old_app
    old_app.build_configurations.each do |c|
      LOCAL_KEYS.each { |k| local[c.name][k] = c.build_settings[k] if c.build_settings[k] }
      old_build = c.build_settings['CURRENT_PROJECT_VERSION'].to_i
      abort("Existing project is at build #{old_build}; raise BUILD in Tools/project.rb first.") if old_build > BUILD.to_i
    end
    embedded_watch = old_app.copy_files_build_phases.any? { |ph| ph.name == 'Embed Watch Content' && !ph.files.empty? }
  end
end
p = Xcodeproj::Project.new('BlackBearLocal.xcodeproj')
app = p.new_target(:application, 'BlackBearLocal', :ios, '18.0')
['App', 'Core', 'NativeCore'].each do |folder|
  g = p.main_group.new_group(folder, folder)
  Dir.glob("#{folder}/*.swift").sort.each do |s|
    app.add_file_references([g.new_file(File.basename(s))])
  end
end
if File.directory?('App/Assets.xcassets')
  assets = p.main_group.find_subpath('App').new_file('Assets.xcassets')
  app.resources_build_phase.add_file_reference(assets)
end
if File.file?('App/BlackBearDownload.json')
  catalog = p.main_group.find_subpath('App').new_file('BlackBearDownload.json')
  app.resources_build_phase.add_file_reference(catalog)
end
privacy = p.main_group.find_subpath('App').new_file('PrivacyInfo.xcprivacy')
app.resources_build_phase.add_file_reference(privacy)
BlackBearWatchTarget.localize(p, app, p.main_group.find_subpath('App'))
native = File.directory?('.build/mlx-swift/Source/Cmlx/mlx/mlx')
phase = app.new_shell_script_build_phase('Embed signed BlackBear model')
phase.shell_path = '/bin/bash'
phase.shell_script = 'exec /bin/bash "$SRCROOT/Tools/embed_bundle_model.sh"'
phase.always_out_of_date = '1' if phase.respond_to?(:always_out_of_date=)
app.build_configurations.each do |c|
  c.build_settings.merge!({
    'PRODUCT_BUNDLE_IDENTIFIER' => 'com.example.blackbearlocal',
    'SWIFT_VERSION' => '5.0',
    'TARGETED_DEVICE_FAMILY' => '1,2',
    'GENERATE_INFOPLIST_FILE' => 'YES',
    'INFOPLIST_KEY_LSApplicationCategoryType' => 'public.app-category.productivity',
    'INFOPLIST_KEY_NSMicrophoneUsageDescription' => '讓你在這台裝置上錄音與製作逐字稿。',
    'INFOPLIST_KEY_NSCameraUsageDescription' => '讓你在這台裝置上錄影，並使用 BlackBear 即時顯示字幕。',
    'INFOPLIST_KEY_UIApplicationSceneManifest_Generation' => 'YES',
    'INFOPLIST_KEY_UILaunchScreen_Generation' => 'YES',
    'INFOPLIST_KEY_CFBundleDisplayName' => '黑熊聽寫',
    'ASSETCATALOG_COMPILER_APPICON_NAME' => 'AppIcon',
    'MARKETING_VERSION' => '1.0.0',
    'CURRENT_PROJECT_VERSION' => BUILD,
    'INFOPLIST_FILE' => 'App/Debug-Info.plist',
    'BLACKBEAR_NATIVE_ENABLED' => (native ? 'YES' : 'NO'),
    'ENABLE_USER_SCRIPT_SANDBOXING' => 'NO',
    'CODE_SIGN_STYLE' => 'Automatic'
  })
  if c.name == 'Release'
    c.build_settings.merge!('TARGETED_DEVICE_FAMILY' => '1', 'INFOPLIST_FILE' => 'App/Release-Info.plist',
      'SUPPORTS_MACCATALYST' => 'NO', 'SUPPORTS_MAC_DESIGNED_FOR_IPHONE_IPAD' => 'NO',
      'SUPPORTS_XR_DESIGNED_FOR_IPHONE_IPAD' => 'NO')
  end
  c.build_settings.merge!(local[c.name])
end
if native
  pkg = p.new(Xcodeproj::Project::Object::XCRemoteSwiftPackageReference)
  pkg.repositoryURL = 'https://github.com/ml-explore/mlx-swift.git'
  pkg.requirement = { 'kind' => 'revision', 'revision' => '00afc1ddefbd31b5440d6423ae7ad34941e13108' }
  p.root_object.package_references << pkg
  verifier = p.new_target(:command_line_tool, 'NativeVerifier', :osx, '15.0')
  g = p.main_group.find_subpath('NativeCore')
  verifier.add_file_references(g.files)
  tests = p.main_group.new_group('Verifier', 'Tests')
  verifier.add_file_references([tests.new_file('NativeVerifier.swift')])
  [app, verifier].each do |target|
    dep = p.new(Xcodeproj::Project::Object::XCSwiftPackageProductDependency)
    dep.package = pkg
    dep.product_name = 'MLX'
    target.package_product_dependencies << dep
    f = p.new(Xcodeproj::Project::Object::PBXBuildFile)
    f.product_ref = dep
    target.frameworks_build_phase.files << f
    target.build_configurations.each do |c|
      c.build_settings['SWIFT_VERSION'] = '5.0'
    end
  end
  verify_scheme = Xcodeproj::XCScheme.new
  verify_scheme.configure_with_targets(verifier, nil, launch_target: true)
  verify_scheme.save_as('BlackBearLocal.xcodeproj', 'NativeVerifier', true)
end
ui = p.new_target(:ui_test_bundle, 'BlackBearUITests', :ios, '18.0')
ui.add_dependency(app)
ui_group = p.main_group.new_group('UI Tests', 'Tests')
ui_files = Dir.glob('Tests/*UITests.swift').map { |f| File.basename(f) }.reject { |f| f == 'WatchUITests.swift' }.sort
ui.add_file_references(ui_files.map { |f| ui_group.new_file(f) })
ui.build_configurations.each do |c|
  c.build_settings.merge!({
    'PRODUCT_BUNDLE_IDENTIFIER' => 'com.example.blackbearlocal.uitests',
    'SWIFT_VERSION' => '5.0',
    'TARGETED_DEVICE_FAMILY' => '1,2',
    'GENERATE_INFOPLIST_FILE' => 'YES',
    'TEST_TARGET_NAME' => 'BlackBearLocal'
  })
  c.build_settings['DEVELOPMENT_TEAM'] = local[c.name]['DEVELOPMENT_TEAM'] if local[c.name]['DEVELOPMENT_TEAM']
end
p.root_object.attributes['TargetAttributes'] ||= {}
p.root_object.attributes['TargetAttributes'][ui.uuid] = { 'TestTargetID' => app.uuid }
watch = BlackBearWatchTarget.install(p, app, embed: embedded_watch || ARGV.include?('--embed-watch'))
watch_tests = BlackBearWatchTarget.ui_tests(p, watch, app)
p.save
BlackBearWatchTarget.scheme(watch, watch_tests)
if native
  pbx = 'BlackBearLocal.xcodeproj/project.pbxproj'
  data = File.read(pbx)
  data = data.gsub('isa = XCRemoteSwiftPackageReference;', 'isa = XCLocalSwiftPackageReference;')
  data = data.sub(/repositoryURL = .*?;\s+requirement = \{[^}]+\};/m, 'relativePath = ".build/mlx-swift";')
  File.write(pbx, data)
end
scheme = Xcodeproj::XCScheme.new
scheme.configure_with_targets(app, ui, launch_target: true)
scheme.save_as('BlackBearLocal.xcodeproj', 'BlackBearLocal', true)
